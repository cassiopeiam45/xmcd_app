#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""XMCD intensity image -> HomCloud 0D persistence (superlevel/sublevel).
Supports saved 5/6-column XMCD TXT and rectangular 2D intensity TXT.
"""
import argparse
import csv
import sys
import re
from pathlib import Path

import numpy as np
import matplotlib
from matplotlib.figure import Figure


def inspect_header(path):
    """Read original XMCD app comment metadata, without using it to modify intensity."""
    header = {}
    with Path(path).open('r', encoding='utf-8-sig', errors='replace') as f:
        for line in f:
            if not line.startswith('#'):
                break
            line = line[1:].strip()
            if ':' in line:
                key, value = line.split(':', 1)
                header[key.strip().lower()] = value.strip()
    return header


def load_xmcd(path, kind='auto', column=None):
    """Return intensity[y,x], x coordinates, y coordinates.

    Typical input from 2-image alignment:
      # cropped_grid: 584 x 491
      # columns: X Y A_ch2_per_ch0 aligned_B_ch2_per_ch0 SUM XMCD
      -30  -25  0.257...  0.262...  0.520...  -0.005...
    The final 6th column is XMCD, not the 5th SUM column.
    """
    path = Path(path)
    header = inspect_header(path)
    try:
        raw = np.loadtxt(path, comments='#', ndmin=2, encoding='utf-8-sig')
    except UnicodeDecodeError:
        raw = np.loadtxt(path, comments='#', ndmin=2, encoding='cp932')
    if raw.ndim != 2 or not raw.size:
        raise ValueError('TXTの数値データを読み取れません。')
    if kind == 'auto':
        # The # columns: label is written by our aligned XMCD exporter.
        if header.get('columns', '').upper().startswith('X Y '):
            kind = 'coordinates'
        elif raw.shape[1] in (5, 6) and raw.shape[0] > raw.shape[1] * 5:
            kind = 'coordinates'
        else:
            kind = 'matrix'
    if kind == 'matrix':
        if column is not None:
            raise ValueError('2D配列モードでは列番号を指定しません。')
        return raw, None, None
    if raw.shape[1] < 3:
        raise ValueError('座標付きデータには少なくともX, Y, intensityの3列が必要です。')
    ci = raw.shape[1] - 1 if column is None else column - 1
    if ci < 2 or ci >= raw.shape[1]:
        raise ValueError('強度列番号は3以上、総列数以下にしてください。')
    x, ix = np.unique(raw[:, 0], return_inverse=True)
    y, iy = np.unique(raw[:, 1], return_inverse=True)
    ny, nx = len(y), len(x)
    if nx * ny != len(raw):
        raise ValueError(f'格子の欠損・重複が疑われます。X={nx}, Y={ny}, '
                         f'行数={len(raw)}, 格子の期待画素数={nx*ny}。')
    linear_idx = iy * nx + ix
    if len(np.unique(linear_idx)) != len(raw):
        raise ValueError('X,Y座標の重複があります。重複画素を解決してから解析してください。')
    grid = np.full((ny, nx), np.nan, dtype=float)
    grid[iy, ix] = raw[:, ci]
    declared = header.get('cropped_grid', '')
    m = re.search(r'(\d+)\s*[xX×]\s*(\d+)', declared)
    if m and (int(m.group(1)), int(m.group(2))) != (nx,ny):
        raise ValueError(f'ヘッダーのcropped_grid={declared}に対して、'
                         f'座標から復元した格子は{nx} x {ny}です。')
    return grid, x, y


def trim_image(img, crop):
    top, bottom, left, right = crop
    if min(crop) < 0 or top+bottom >= img.shape[0] or left+right >= img.shape[1]:
        raise ValueError('Crop量が画像サイズ以上です。')
    yy = slice(top, img.shape[0]-bottom if bottom else None)
    xx = slice(left, img.shape[1]-right if right else None)
    return img[yy, xx]


def contrast_display(img, method='auto_global', low_pct=1.0, high_pct=99.0, sigma=30.0):
    """Visualization only: return grayscale uint8 and adjusted float image/limits.

    Never use this result as input to persistent homology.
    """
    if not (0 <= low_pct < high_pct <= 100):
        raise ValueError('Percentiles must satisfy 0 <= low < high <= 100.')
    if method not in ('auto_global', 'auto_local'):
        raise ValueError(f'Unknown contrast method: {method}')
    data = np.asarray(img, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError('Contrast display requires finite values.')
    if method == 'auto_local':
        if sigma <= 0 or not np.isfinite(sigma):
            raise ValueError('Local contrast sigma must be positive.')
        from scipy.ndimage import gaussian_filter
        # Display-only background reduction; no effect on PH input.
        viewed = data - gaussian_filter(data, sigma=sigma, mode='reflect')
    else:
        viewed = data
    lo, hi = np.percentile(viewed, (low_pct, high_pct))
    if hi <= lo:
        lo, hi = float(np.min(viewed)), float(np.max(viewed))
    if hi <= lo:
        hi = lo + max(abs(lo) * 1e-9, 1e-12)
    base = np.uint8(np.clip((viewed-lo)/(hi-lo)*255, 0, 255))
    return base, viewed, float(lo), float(hi)


def choose_pd_limits(births, deaths, image, axis_mode='fixed', axis_min=-0.03, axis_max=0.03):
    """Return identical axis bounds for Birth and Death, shared across output PDs."""
    if axis_mode not in ('auto', 'fixed'):
        raise ValueError('PD axis mode must be auto or fixed.')
    if axis_mode == 'fixed':
        lo, hi = float(axis_min), float(axis_max)
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError('PD fixed axis limits require finite Min < Max.')
        return lo, hi
    finite = np.concatenate((np.asarray(births, float).ravel(),
                             np.asarray(deaths, float).ravel()))
    finite = finite[np.isfinite(finite)]
    if finite.size:
        lo, hi = float(np.min(finite)), float(np.max(finite))
    else:
        lo, hi = float(np.nanmin(image)), float(np.nanmax(image))
    pad = max((hi - lo)*0.05, 1e-8)
    return lo-pad, hi+pad


def apply_pd_axes(ax, bounds):
    lo, hi = bounds
    ax.plot([lo, hi], [lo, hi], ls='--', color='gray', lw=.9)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal', adjustable='box')


def make_inverse_figure(hc, pd, img, mode, top_n, minimum_persistence, dest,
                        contrast_method="auto_global", low_pct=1, high_pct=99, sigma=30,
                        pd_bounds=(-0.03, 0.03)):
    """Use HomCloud's own pair->pixel rendering, avoiding coordinate-order guesses."""
    if top_n < 1:
        raise ValueError('Top N must be at least 1.')
    if minimum_persistence < 0 or not np.isfinite(minimum_persistence):
        raise ValueError('Minimum persistence must be a finite number >= 0.')
    ranked = []
    for pair in pd.pairs():
        birth = float(pair.birth_time())
        death = float(pair.death_time())
        pers = birth - death if mode == 'superlevel' else death - birth
        if np.isfinite(pers) and pers >= minimum_persistence and pers > 0:
            ranked.append((pers, pair, birth, death))
    ranked.sort(key=lambda record: record[0], reverse=True)
    selected = ranked[:top_n]

    # Display normalization does NOT modify original XMCD values used for PH.
    base, viewed, display_lo, display_hi = contrast_display(
        img, contrast_method, low_pct, high_pct, sigma)
    if selected:
        overlay = hc.draw_birthdeath_pixels_2d(
            [entry[1] for entry in selected], base,
            draw_birth=True, draw_death=True, draw_line=True,
            marker_type='filled-diamond', marker_size=5,
        )
        rgb = np.asarray(overlay.convert('RGB'))
    else:
        rgb = np.repeat(base[:, :, None], 3, axis=2)

    fig = Figure(figsize=(12.4, 5.7), dpi=130, layout='constrained')
    axes = fig.subplots(1, 3, gridspec_kw={'width_ratios': [1, 1, .86]})
    axes[0].imshow(base, cmap='gray', vmin=0, vmax=255, origin='upper')
    axes[0].set_title('Display-adjusted XMCD (PH uses original)')
    axes[1].imshow(rgb, origin='upper')
    axes[1].set_title(f'Top {len(selected)} birth/death pairs (enhanced)')
    for ax in axes[:2]:
        ax.set_xlabel('x pixel')
        ax.set_ylabel('y pixel (top to bottom)')
    ax = axes[2]
    births = np.asarray(pd.births, dtype=float)
    deaths = np.asarray(pd.deaths, dtype=float)
    valid = np.isfinite(births) & np.isfinite(deaths)
    if np.any(valid):
        ax.scatter(births[valid], deaths[valid], color='#9ba9b6', alpha=.22, s=6, rasterized=True)
    if selected:
        sb = [entry[2] for entry in selected]
        sd = [entry[3] for entry in selected]
        ax.scatter(sb, sd, color='#e34b37', s=32, edgecolors='white', linewidths=.4, zorder=4)
        for rank, entry in enumerate(selected, start=1):
            ax.annotate(str(rank), (entry[2], entry[3]), xytext=(4, 4),
                        textcoords='offset points', fontsize=7)
    apply_pd_axes(ax, pd_bounds)
    ax.set_xlabel('Birth intensity')
    ax.set_ylabel('Death intensity')
    ax.set_title('Selected pairs on H0 PD')
    ax.grid(alpha=.14)
    fig.suptitle('Red: birth  |  Blue: death  |  Green: pairing  |  Contrast: '+contrast_method, fontsize=11)
    fig.savefig(dest / 'birth_death_on_xmcd.png', dpi=165)
    with (dest / 'top_pairs.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['rank', 'birth_intensity', 'death_intensity', 'persistence',
                         'birth_pixel_homcloud', 'death_pixel_homcloud'])
        for rank, (pers, pair, birth, death) in enumerate(selected, start=1):
            # Position output is in HomCloud's own indexing, not inferred X/Y coordinates.
            bpos = getattr(pair, 'birth_position', None)
            dpos = getattr(pair, 'death_position', None)
            writer.writerow([rank, format(birth, '.12g'), format(death, '.12g'),
                             format(pers, '.12g'), str(bpos), str(dpos)])
    return fig, len(selected), len(ranked)


def process(path, output=None, mode='superlevel', kind='auto', column=None,
            crop=(0, 0, 0, 0), keep_zero=False, dimension=0,
            top_n=10, minimum_persistence=0.0,
            contrast_method='auto_global', contrast_low=1.0,
            contrast_high=99.0, contrast_sigma=30.0,
            pd_axis_mode='fixed', pd_axis_min=-0.03, pd_axis_max=0.03):
    if mode not in ('superlevel','sublevel'):
        raise ValueError('modeはsuperlevelまたはsublevelです。')
    if dimension not in (0,1):
        raise ValueError('dimensionは0または1です。')
    if pd_axis_mode == 'fixed':
        choose_pd_limits([], [], np.array([0.0]), pd_axis_mode, pd_axis_min, pd_axis_max)
    img, x, y = load_xmcd(path, kind, column)
    img = trim_image(img, crop)
    if not np.isfinite(img).all():
        n = int(np.size(img)-np.count_nonzero(np.isfinite(img)))
        raise ValueError(f'{n}個のNaN/Inf画素があります。ROIをトリミングするか、欠損のないTXTを使用してください。'
                         ' NaNを0に置換すると人工的な構造ができるため自動補完しません。')
    if min(img.shape)<2:
        raise ValueError('画像は縦横とも2画素以上必要です。')
    try:
        import homcloud.interface as hc
    except ImportError as e:
        raise RuntimeError('HomCloudがありません。py -m pip install homcloud でインストールしてください。') from e
    path = Path(path)
    dest = Path(output) if output else path.parent / f'{path.stem}_PH_{mode}_H{dimension}'
    dest.mkdir(parents=True, exist_ok=True)
    pdgm = dest / 'persistence.pdgm'
    hc.PDList.from_bitmap_levelset(np.asarray(img, dtype=np.float64), mode, save_to=str(pdgm))
    pd = hc.PDList(str(pdgm)).dth_diagram(dimension)
    births = np.asarray(pd.births, dtype=float)
    deaths = np.asarray(pd.deaths, dtype=float)
    good = np.isfinite(births) & np.isfinite(deaths)
    births, deaths = births[good], deaths[good]
    pd_bounds = choose_pd_limits(births, deaths, img, pd_axis_mode, pd_axis_min, pd_axis_max)
    life = (births-deaths) if mode == 'superlevel' else (deaths-births)
    table = np.stack([births,deaths,life],axis=1) if len(births) else np.empty((0,3))
    # Keep all finite pairs (including zero-length ones) for a faithful export.
    np.savetxt(dest/'birth_death_persistence.csv',table,delimiter=',',fmt='%.12g',
               header='birth,death,persistence',comments='')
    if not keep_zero:
        visible = life > max(np.ptp(img)*1e-9, 1e-15)
    else:
        visible = np.ones(len(life),dtype=bool)
    fig = Figure(figsize=(11.5,4.3),dpi=140,layout='constrained')
    ax=fig.subplots(1,2)
    _, viewed, vlo, vhi = contrast_display(img, contrast_method, contrast_low, contrast_high, contrast_sigma)
    im=ax[0].imshow(viewed,cmap='gray',origin='lower',vmin=vlo,vmax=vhi)
    ax[0].set_title('XMCD display (contrast adjusted)')
    ax[0].set_xlabel('x pixel');ax[0].set_ylabel('y pixel')
    fig.colorbar(im,ax=ax[0],shrink=.8,label='Display intensity (local mode: offset removed)')
    if len(births):
        ax[1].scatter(births[visible],deaths[visible],s=8,c='#236a9d',alpha=.5,rasterized=True)
    else:
        ax[1].text(.5,.5,'No finite birth-death pairs',ha='center',va='center',transform=ax[1].transAxes)
    apply_pd_axes(ax[1], pd_bounds)
    ax[1].set_xlabel('Birth intensity')
    ax[1].set_ylabel('Death intensity')
    ax[1].set_title(f'H{dimension} Persistence diagram ({mode})')
    ax[1].grid(alpha=.12)
    fig.savefig(dest/'xmcd_and_pd.png',dpi=175)
    inverse_fig = None
    inverse_count = 0
    if dimension == 0:
        inverse_fig, inverse_count, candidates = make_inverse_figure(
            hc, pd, img, mode, top_n, minimum_persistence, dest,
            contrast_method, contrast_low, contrast_high, contrast_sigma,
            pd_bounds=pd_bounds)

    summary=(f'Input: {path}\nMode: {mode}\nDimension: H{dimension}\n'
             f'Image shape (Y, X): {img.shape}\n'
             f'PD axes (Birth and Death): {pd_axis_mode}; min={pd_bounds[0]:.9g}; max={pd_bounds[1]:.9g}\n'
             f'Display contrast only: {contrast_method}; percentiles={contrast_low},{contrast_high}; sigma={contrast_sigma} pixels\n'
             f'Intensity min/max/mean: {img.min():.9g}, {img.max():.9g}, {img.mean():.9g}\n'
             f'Finite pairs: {len(table)}\n'
             f'Non-zero pairs: {int(np.count_nonzero(visible)) if not keep_zero else int(np.count_nonzero(life>0))}\n'
             f'Max persistence (finite pairs): {float(np.max(life)) if len(life) else 0:.9g}\n'
             f'Inverse selected pairs: {inverse_count} (Top N={top_n}, minimum={minimum_persistence})\n'
             'Red birth, blue death, green pairing line in birth_death_on_xmcd.png.\n'
             'Essential/infinite classes are not included in the CSV or scatter plot.\n'
             'Values in CSV are unscaled original XMCD intensity values.\n'
             'Interpretation: intensity persistence is NOT a physical domain size.\n')
    (dest/'summary.txt').write_text(summary,encoding='utf-8')
    return dest, fig, inverse_fig, summary


def launch_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    root=tk.Tk();root.title('XMCD Persistent Homology - HomCloud');root.geometry('1180x800')
    frm=ttk.Frame(root,padding=12);frm.pack(fill='both',expand=True)
    path=tk.StringVar();kind=tk.StringVar(value='auto');mode=tk.StringVar(value='superlevel')
    dim=tk.StringVar(value='0');column=tk.StringVar(value='');crop=tk.StringVar(value='0,0,0,0')
    top_n=tk.StringVar(value='10');min_persistence=tk.StringVar(value='0')
    contrast=tk.StringVar(value='auto_global'); pct_low=tk.StringVar(value='1');pct_high=tk.StringVar(value='99');sigma=tk.StringVar(value='30')
    pd_axis_mode=tk.StringVar(value='fixed'); pd_axis_min=tk.StringVar(value='-0.03'); pd_axis_max=tk.StringVar(value='0.03')
    status=tk.StringVar(value='OPEN TXT: #付き6列の位置合わせ済みTXTを選択してください。6列目XMCDを使用します。')
    row=ttk.Frame(frm);row.pack(fill='x',pady=4)
    ttk.Label(row,text='TXT file:').pack(side='left')
    ttk.Entry(row,textvariable=path).pack(side='left',fill='x',expand=True,padx=8)
    def open_and_preview():
        selected = filedialog.askopenfilename(filetypes=[('Text data','*.txt *.dat *.csv'),('All files','*.*')])
        if not selected:
            return
        path.set(selected)
        preview()
    ttk.Button(row,text='OPEN TXT + PREVIEW',command=open_and_preview).pack(side='left')
    row=ttk.Frame(frm);row.pack(fill='x',pady=7)
    ttk.Label(row,text='Input:').pack(side='left')
    ttk.Combobox(row,textvariable=kind,values=['auto','coordinates','matrix'],width=13,state='readonly').pack(side='left',padx=5)
    ttk.Label(row,text='XMCD column (1-based, blank = last):').pack(side='left',padx=(14,4))
    ttk.Entry(row,textvariable=column,width=5).pack(side='left')
    ttk.Label(row,text='Filtration:').pack(side='left',padx=(15,4))
    ttk.Combobox(row,textvariable=mode,values=['superlevel','sublevel'],width=12,state='readonly').pack(side='left')
    ttk.Label(row,text='H:').pack(side='left',padx=(15,4))
    ttk.Combobox(row,textvariable=dim,values=['0','1'],width=4,state='readonly').pack(side='left')
    row=ttk.Frame(frm);row.pack(fill='x',pady=5)
    ttk.Label(row,text='Crop pixels (top,bottom,left,right):').pack(side='left')
    ttk.Entry(row,textvariable=crop,width=16).pack(side='left',padx=7)
    ttk.Label(row,text='NaN/Inf cannot be used. Crop if they occur only at the edges.').pack(side='left',padx=12)
    row=ttk.Frame(frm);row.pack(fill='x',pady=4)
    ttk.Label(row,text='Inverse analysis (H0 only): Top N').pack(side='left')
    ttk.Entry(row,textvariable=top_n,width=6).pack(side='left',padx=(5,16))
    ttk.Label(row,text='Minimum persistence:').pack(side='left')
    ttk.Entry(row,textvariable=min_persistence,width=11).pack(side='left',padx=5)
    ttk.Label(row,text='Red=birth, Blue=death, Green=pairing line').pack(side='left',padx=12)
    row_contrast=ttk.Frame(frm);row_contrast.pack(fill='x',pady=4)
    ttk.Label(row_contrast,text='Display contrast (PH data unchanged):').pack(side='left')
    ttk.Combobox(row_contrast,textvariable=contrast,values=['auto_global','auto_local'],
                 width=16,state='readonly').pack(side='left',padx=6)
    ttk.Label(row_contrast,text='Low %:').pack(side='left',padx=(8,2))
    ttk.Entry(row_contrast,textvariable=pct_low,width=5).pack(side='left')
    ttk.Label(row_contrast,text='High %:').pack(side='left',padx=(8,2))
    ttk.Entry(row_contrast,textvariable=pct_high,width=5).pack(side='left')
    ttk.Label(row_contrast,text='Local sigma (pixels):').pack(side='left',padx=(8,2))
    ttk.Entry(row_contrast,textvariable=sigma,width=5).pack(side='left')
    ttk.Label(row_contrast,text='auto_local removes gradual background ONLY in display').pack(side='left',padx=8)
    row_pd=ttk.Frame(frm);row_pd.pack(fill='x',pady=4)
    ttk.Label(row_pd,text='PD graph range (Birth = Death axes):').pack(side='left')
    ttk.Combobox(row_pd,textvariable=pd_axis_mode,values=['fixed','auto'],width=8,
                 state='readonly').pack(side='left',padx=6)
    ttk.Label(row_pd,text='Min:').pack(side='left',padx=(10,2))
    ttk.Entry(row_pd,textvariable=pd_axis_min,width=10).pack(side='left')
    ttk.Label(row_pd,text='Max:').pack(side='left',padx=(10,2))
    ttk.Entry(row_pd,textvariable=pd_axis_max,width=10).pack(side='left')
    ttk.Label(row_pd,text='Fixed: same limits for every image; points outside range are hidden (not deleted).').pack(side='left',padx=12)
    plot_host=ttk.Frame(frm);plot_host.pack(fill='both',expand=True,pady=(8,4))
    def show_figure(fig):
        for child in plot_host.winfo_children():child.destroy()
        canvas=FigureCanvasTkAgg(fig,master=plot_host)
        canvas.draw();canvas.get_tk_widget().pack(fill='both',expand=True)
    def preview():
        if not path.get() or not Path(path.get()).exists():
            messagebox.showerror('File not found','Please select a TXT file.');return
        try:
            img,x,y=load_xmcd(path.get(),kind.get(),
                              int(column.get()) if column.get().strip() else None)
            header=inspect_header(path.get())
            fig=Figure(figsize=(9.5,5.6),dpi=110,layout='constrained')
            ax=fig.subplots()
            finite=img[np.isfinite(img)]
            if not finite.size:
                raise ValueError('有効なXMCD画素がありません。')
            _,viewed,lo,hi=contrast_display(img,contrast.get(),float(pct_low.get()),float(pct_high.get()),float(sigma.get()))
            extent=[float(x[0]),float(x[-1]),float(y[0]),float(y[-1])] if x is not None else None
            artist=ax.imshow(viewed,origin='lower',extent=extent,aspect='equal',
                             cmap='gray',vmin=lo,vmax=hi)
            ax.set_title(f'Preview: XMCD intensity  ({img.shape[1]} x {img.shape[0]})')
            ax.set_xlabel('X coordinate' if x is not None else 'X pixel')
            ax.set_ylabel('Y coordinate' if y is not None else 'Y pixel')
            fig.colorbar(artist,ax=ax,label='Display intensity (auto_local: detrended)')
            show_figure(fig)
            missing=int(np.count_nonzero(~np.isfinite(img)))
            columns=header.get('columns','(not declared)')
            status.set(f'Loaded: {Path(path.get()).name}  |  grid X x Y = {img.shape[1]} x {img.shape[0]}  '
                       f'|  pixels = {img.size}  |  invalid = {missing}  |  intensity = final column\n'
                       f'Header columns: {columns}\n'
                       '表示用の色スケールはPHの計算に影響しません。RUN PHで解析します。')
        except Exception as e:
            messagebox.showerror('Load error',str(e));status.set(str(e))
    ttk.Button(row,text='PREVIEW',command=preview).pack(side='right',padx=5)
    ttk.Label(frm,textvariable=status,wraplength=1100,justify='left').pack(fill='x',pady=(5,0))
    def run():
        if not path.get() or not Path(path.get()).exists():
            messagebox.showerror('File not found','Please select a TXT file.');return
        try:
            vals=tuple(int(s.strip()) for s in crop.get().split(','))
            if len(vals)!=4:raise ValueError('Crop must contain 4 comma-separated numbers.')
            dest,fig,inverse_fig,summary=process(path.get(),mode=mode.get(),kind=kind.get(),
                                     column=int(column.get()) if column.get().strip() else None,
                                     crop=vals,dimension=int(dim.get()),
                                     top_n=int(top_n.get()),
                                     minimum_persistence=float(min_persistence.get()),
                                     contrast_method=contrast.get(),
                                     contrast_low=float(pct_low.get()),
                                     contrast_high=float(pct_high.get()),
                                     contrast_sigma=float(sigma.get()),
                                     pd_axis_mode=pd_axis_mode.get(),
                                     pd_axis_min=float(pd_axis_min.get()),
                                     pd_axis_max=float(pd_axis_max.get()))
            show_figure(inverse_fig if inverse_fig is not None else fig)
            status.set(f'Saved to: {dest}\n'+summary.replace('\n','  |  '))
            messagebox.showinfo('Analysis complete',f'PNG, CSV, .pdgm, summary saved to:\n{dest}\n\nH0 inverse image: birth_death_on_xmcd.png')
        except Exception as e:
            messagebox.showerror('Analysis error',str(e));status.set(str(e))
    ttk.Button(row,text='RUN PH + SAVE PNG / CSV',command=run).pack(side='right',padx=6)
    root.mainloop()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('txt',nargs='?',help='Input TXT. Omit to start GUI.')
    ap.add_argument('--mode',choices=['superlevel','sublevel'],default='superlevel')
    ap.add_argument('--kind',choices=['auto','matrix','coordinates'],default='auto')
    ap.add_argument('--column',type=int,help='1-based intensity column (default last)')
    ap.add_argument('--dimension',type=int,choices=[0,1],default=0)
    ap.add_argument('--crop',type=int,nargs=4,default=(0,0,0,0),metavar=('TOP','BOTTOM','LEFT','RIGHT'))
    ap.add_argument('--output')
    ap.add_argument('--top',type=int,default=10,help='Inverse H0: top N finite pairs')
    ap.add_argument('--min-persistence',type=float,default=0.0)
    ap.add_argument('--contrast',choices=['auto_global','auto_local'],default='auto_global')
    ap.add_argument('--contrast-low',type=float,default=1.0)
    ap.add_argument('--contrast-high',type=float,default=99.0)
    ap.add_argument('--contrast-sigma',type=float,default=30.0)
    ap.add_argument('--pd-axis',choices=['fixed','auto'],default='fixed')
    ap.add_argument('--pd-min',type=float,default=-0.03)
    ap.add_argument('--pd-max',type=float,default=0.03)
    args=ap.parse_args()
    if not args.txt:
        launch_gui();return
    dest,fig,inverse_fig,summary=process(args.txt,args.output,args.mode,args.kind,args.column,
                                         args.crop,dimension=args.dimension,top_n=args.top,
                                         minimum_persistence=args.min_persistence,
                                         contrast_method=args.contrast,
                                         contrast_low=args.contrast_low,
                                         contrast_high=args.contrast_high,
                                         contrast_sigma=args.contrast_sigma,
                                         pd_axis_mode=args.pd_axis,
                                         pd_axis_min=args.pd_min, pd_axis_max=args.pd_max)
    print(summary);print('Output:',dest)

if __name__=='__main__':
    main()
