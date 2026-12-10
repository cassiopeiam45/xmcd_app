#!/usr/bin/env python3
"""XMCD interactive alignment GUI. Run: py xmcd_alignment_gui.py
Dependencies: numpy scipy matplotlib opencv-python (optional, for faster search).
"""
from pathlib import Path
import threading
import queue
import re
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import correlate2d
from matplotlib.figure import Figure
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None


def compute_xmcd_fft(image, x, y, hann=True):
    """2-D FFT of final XMCD; frequency axes are cycles per XY coordinate unit.

    Subtract finite-pixel mean to suppress DC. Invalid pixels become zero
    after mean-subtraction, preventing NaNs from propagating through FFT.
    """
    image=np.asarray(image,dtype=float)
    x=np.asarray(x,dtype=float)
    y=np.asarray(y,dtype=float)
    if image.ndim!=2 or image.shape!=(len(y),len(x)) or min(image.shape)<2:
        raise ValueError('FFT input must be a 2-D image with matching X and Y coordinates.')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('FFT coordinates must be finite.')
    sx=np.diff(x); sy=np.diff(y)
    if not (np.all(sx>0) and np.all(sy>0)):
        raise ValueError('FFT X/Y coordinates must be strictly increasing.')
    dx=float(np.mean(sx));dy=float(np.mean(sy))
    if not (np.allclose(sx,dx,rtol=1e-3,atol=1e-9) and np.allclose(sy,dy,rtol=1e-3,atol=1e-9)):
        raise ValueError('FFT requires a uniformly sampled X/Y grid.')
    valid=np.isfinite(image)
    if valid.sum()<4:
        raise ValueError('Too few valid XMCD pixels for Fourier transform.')
    centered=np.where(valid,image-float(np.mean(image[valid])),0.0)
    if hann:
        window=np.outer(np.hanning(len(y)),np.hanning(len(x)))
        centered*=window
    fft=np.fft.fftshift(np.fft.fft2(centered))
    amplitude=np.abs(fft)
    log_amplitude=np.log10(1.0+amplitude)
    qx=np.fft.fftshift(np.fft.fftfreq(len(x),d=dx))
    qy=np.fft.fftshift(np.fft.fftfreq(len(y),d=dy))
    return qx,qy,amplitude,log_amplitude


def load_data(path, numerator='ch2', denominator='ch0'):
    with open(path, encoding='utf-8-sig', errors='replace') as f:
        names = f.readline().lstrip('#').split()
    cols = {n.lower(): i for i,n in enumerate(names)}
    for name in ('x','y',numerator.lower(),denominator.lower()):
        if name not in cols:
            raise ValueError(f'{Path(path).name}: column {name} missing. Found {names}')
    raw = np.loadtxt(path, skiprows=1)
    if raw.ndim != 2:
        raise ValueError('Unexpected table shape')
    # Beamline headers may include extra detector names and acquisition date/time.
    if any(cols[key] >= raw.shape[1] for key in ('x','y',numerator.lower(),denominator.lower())):
        raise ValueError('Selected signal column is not present in numeric data')
    x,y = raw[:,cols['x']],raw[:,cols['y']]
    xs,ys = np.unique(x),np.unique(y)
    nx,ny = len(xs),len(ys)
    if nx*ny != len(raw):
        raise ValueError('Incomplete or irregular XY grid')
    ix,iy=np.searchsorted(xs,x),np.searchsorted(ys,y)
    flat=iy*nx+ix
    if np.unique(flat).size != len(raw):
        raise ValueError('Duplicate XY positions')
    with np.errstate(divide='ignore',invalid='ignore'):
        ratio=raw[:,cols[numerator.lower()]]/raw[:,cols[denominator.lower()]]
    z=np.full((ny,nx),np.nan)
    z[iy,ix]=ratio
    good=np.isfinite(z)
    if good.sum()<z.size*.7:
        raise ValueError('Too many invalid signal ratios')
    return {'path':path,'names':names,'raw':raw,'x':xs,'y':ys,'z':z,'good':good}


def clean(z):
    ok=np.isfinite(z)
    return np.where(ok,z,np.median(z[ok]))


def hp(z,sigma):
    a=clean(z)
    h=a-gaussian_filter(a,sigma=sigma,mode='reflect')
    sd=h.std()
    if sd<1e-12: raise ValueError('Image has too little structure for matching')
    return (h/sd).astype(np.float32)


def shift_image(z,dx,dy,order=1):
    yy,xx=np.indices(z.shape,dtype=float)
    return map_coordinates(z,[yy-dy,xx-dx],order=order,mode='constant',cval=np.nan,prefilter=False)


def ncc(a,b):
    a=a-a.mean();b=b-b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.sum(a*b)/den) if den>1e-9 else float('nan')


def automatic_search_limits(shape):
    """Choose a broad, feasible displacement window without user input.

    A central template is retained for meaningful overlap at large offsets.
    This covers a few pixels through dozens (and often over 100 px), depending
    on the measured image dimensions. Never claim to cover arbitrary shifts.
    """
    ny, nx = shape
    if min(nx, ny) < 70:
        raise ValueError('Images are too small for reliable automatic wide-area matching')
    rx = min(200, max(1, int(nx * .30)))
    ry = min(200, max(1, int(ny * .30)))
    return rx, ry


def displacement_band(dx, dy):
    d = max(abs(dx), abs(dy))
    if d <= 10: return 0
    if d <= 30: return 1
    if d <= 60: return 2
    if d <= 120: return 3
    return 4


def find_candidates(a, b, sigmas=(10, 20, 40), fractions=(.30, .45, .60),
                    max_shift=None, peaks_per_band=3, max_candidates=30):
    """Auto wide integer search, with candidates reserved across displacement bands.

    max_shift is an optional programmatic override for tests, never a GUI input.
    It is not necessary to guess the approximate offset in advance.
    """
    if cv2 is None:
        raise RuntimeError('Install OpenCV: py -m pip install opencv-python')
    if a.shape != b.shape:
        raise ValueError('Images must have the same shape')
    ny, nx = a.shape
    if max_shift is None:
        rx, ry = automatic_search_limits(a.shape)
    elif isinstance(max_shift, (tuple, list)):
        rx, ry = map(int, max_shift)
    else:
        rx = ry = int(max_shift)
    if min(rx, ry) < 1 or 2 * rx >= nx - 24 or 2 * ry >= ny - 24:
        raise ValueError('Requested shift range would leave too little overlap')

    out = []
    for sigma in sigmas:
        ah, bh = hp(a, sigma), hp(b, sigma)
        for frac in fractions:
            # Make sure each template fits B at *every* displacement in the
            # automatically selected horizontal and vertical ranges.
            th = max(24, min(round(ny * frac), ny - 2 * ry))
            tw = max(24, min(round(nx * frac), nx - 2 * rx))
            top, left = (ny - th) // 2, (nx - tw) // 2
            template = ah[top:top + th, left:left + tw]
            scoremap = cv2.matchTemplate(bh, template, cv2.TM_CCOEFF_NORMED)
            y0, y1 = max(0, top - ry), min(scoremap.shape[0], top + ry + 1)
            x0, x1 = max(0, left - rx), min(scoremap.shape[1], left + rx + 1)
            window = scoremap[y0:y1, x0:x1]
            if not window.size:
                continue
            yi, xi = np.indices(window.shape)
            dx_grid = left - (xi + x0)
            dy_grid = top - (yi + y0)
            bands = np.maximum(np.abs(dx_grid), np.abs(dy_grid))
            band_masks = [bands <= 10,
                          (bands > 10) & (bands <= 30),
                          (bands > 30) & (bands <= 60),
                          (bands > 60) & (bands <= 120),
                          bands > 120]
            for sign in (1, -1):
                signed = sign * window
                for band_num, mask in enumerate(band_masks):
                    if not mask.any():
                        continue
                    values = np.where(mask & np.isfinite(signed), signed, -2.0).astype(np.float32)
                    local_max = cv2.dilate(values, np.ones((7, 7), dtype=np.uint8))
                    peaks = np.argwhere(mask & np.isfinite(signed) & (values >= local_max - 1e-7))
                    if not len(peaks):
                        continue
                    best = sorted(peaks, key=lambda rc:float(signed[rc[0], rc[1]]), reverse=True)
                    for py, px in best[:peaks_per_band]:
                        py, px = int(py), int(px)
                        dx, dy = int(dx_grid[py, px]), int(dy_grid[py, px])
                        out.append({'sigma':sigma,'fraction':frac,'sign':sign,
                                    'dx':float(dx),'dy':float(dy),
                                    'ncc':float(window[py,px]),
                                    'band':band_num,'stage':'integer'})

    # Merge near-duplicate positions: multiple templates may agree on one spot.
    unique = []
    for c in sorted(out, key=lambda c:abs(c['ncc']), reverse=True):
        if not any((c['dx']-r['dx'])**2 + (c['dy']-r['dy'])**2 < 9 for r in unique):
            unique.append(c)
    if not unique:
        raise ValueError('No reliable integer-pixel matching candidates were found')

    # Include promising options from short and long displacement ranges, even
    # when the absolute highest score happens to be far away from the true peak.
    chosen = []
    for band in range(5):
        subset = [c for c in unique if c['band'] == band]
        for c in subset[:4]:
            if len(chosen) < max_candidates:
                chosen.append(c)
    for c in unique:
        if len(chosen) >= max_candidates:
            break
        if c not in chosen:
            chosen.append(c)
    return sorted(chosen, key=lambda c:abs(c['ncc']), reverse=True)


def refine_candidate(a, b, c, radius=1.0, step=0.1):
    """Refine a chosen *integer* shift with a template inside its actual overlap.

    The overlap-aware crop allows refining 50+ pixel offsets without taking
    samples outside image B. Candidate shifts beyond available overlap are
    rejected rather than silently sampled from constant/nearest padding.
    """
    sigma, frac, sign = c['sigma'], c['fraction'], c['sign']
    ah, bh = hp(a, sigma), hp(b, sigma)
    ny, nx = a.shape
    dx0, dy0 = float(c['dx']), float(c['dy'])
    margin = radius + 2.0
    left_bound = max(0, int(np.ceil(dx0 + margin)))
    right_bound = min(nx, int(np.floor(nx + dx0 - margin)))
    top_bound = max(0, int(np.ceil(dy0 + margin)))
    bottom_bound = min(ny, int(np.floor(ny + dy0 - margin)))
    ow, oh = right_bound - left_bound, bottom_bound - top_bound
    if ow < 24 or oh < 24:
        raise ValueError('The selected displacement has too little image overlap')
    tw = min(ow, max(24, round(ow * frac)))
    th = min(oh, max(24, round(oh * frac)))
    left = left_bound + (ow - tw) // 2
    top = top_bound + (oh - th) // 2
    template = ah[top:top + th, left:left + tw]
    yy, xx = np.mgrid[top:top + th, left:left + tw]
    scores = []
    offsets = np.round(np.arange(-radius, radius + step/2, step), 5)
    for oy in offsets:
        for ox in offsets:
            dx, dy = dx0 + float(ox), dy0 + float(oy)
            sample = map_coordinates(bh,[yy-dy, xx-dx],order=1,
                                     mode='constant',cval=np.nan,prefilter=False)
            if not np.isfinite(sample).all():
                continue
            score = ncc(template, sample)
            if np.isfinite(score):
                scores.append({'sigma':sigma,'fraction':frac,'sign':sign,
                               'dx':round(dx,2),'dy':round(dy,2),
                               'ncc':score,'stage':'refined'})
    if not scores:
        raise ValueError('No valid subpixel positions for the selected candidate')
    scores.sort(key=lambda r:sign * r['ncc'],reverse=True)
    return scores[0], scores


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('XMCD Image Alignment - automatic wide-range / 0.1 px refinement')
        self.geometry('1560x960')
        self.minsize(1040,720)
        self.a=self.b=None
        self.results=[]
        self.stage='idle'
        self.coarse_results=[]
        self.refined_results=[]
        self.batch_results=[]
        self.q=queue.Queue()
        self.ref=tk.StringVar();self.mov=tk.StringVar()
        self.num=tk.StringVar(value='ch2');self.den=tk.StringVar(value='ch0')
        self.dx=tk.DoubleVar(value=0);self.dy=tk.DoubleVar(value=0)
        self.mode=tk.StringVar(value='XMCD difference')
        self.diff_order=tk.StringVar(value='A - B')
        self.palette=tk.StringVar(value='No colormap (grayscale)')
        self.hidden_candidates=set()
        self.scale_mode=tk.StringVar(value='Auto shared (98%)')
        self.final_lower=tk.DoubleVar(value=-0.01)
        self.final_upper=tk.DoubleVar(value=0.01)
        self.final_limits_user_set=False
        self.final_show_colorbar=tk.BooleanVar(value=True)
        self.final_save_image_only=tk.BooleanVar(value=True)
        # Empty text means omit that label from the PNG and preview.
        self.final_title=tk.StringVar(value='')
        self.final_caption=tk.StringVar(value='')
        self.final_xlabel=tk.StringVar(value='')
        self.final_ylabel=tk.StringVar(value='')
        self.final_cbar_label=tk.StringVar(value='Intensity')
        self.final_confirmed=False
        self.final_dxdy=None
        self.final_selected_idx=None
        self.reopened_final=None
        self.fft_hann=tk.BooleanVar(value=True)
        self.fft_vmax=tk.StringVar(value='')
        self.fft_title=tk.StringVar(value='')  # Blank means no FFT image title.
        self.fft_display_mode=tk.StringVar(value='Log amplitude')
        self.fft_colormap=tk.StringVar(value='gray')
        self.fft_data=None
        self.fft_note=tk.StringVar(value='Confirm final alignment or open a saved final TXT, then compute FFT.')
        self.final_note=tk.StringVar(value='After refining to 0.1 px, select the desired result and click Confirm final alignment.')
        self.final_mean_display=tk.StringVar(value='Mean XMCD intensity: --')
        self.blue=tk.DoubleVar(value=-0.08)
        self.red=tk.DoubleVar(value=0.08)
        self.gallery_items=[]
        self.gallery_axes=[]
        self.gallery_pick={}
        self.gallery_data=[]
        self.gallery_sums=[]
        self.compare_selected=set()
        self.compare_vars={}
        self.exclude_selected=set()
        self.exclude_vars={}
        self.status=tk.StringVar(value='Load two TXT files. Search range is determined automatically from image size.')
        self.build()
        self.after(100,self.poll)

    def build(self):
        root=ttk.Frame(self,padding=10);root.pack(fill='both',expand=True)
        files=ttk.LabelFrame(root,text='1. Load images',padding=8);files.pack(fill='x')
        self.files_frame=files
        # After loading, replace the large file browser with a compact summary.
        compact=ttk.Frame(root,padding=(4,3))
        self.compact_files_frame=compact
        self.loaded_files_note=tk.StringVar(value='')
        ttk.Label(compact,textvariable=self.loaded_files_note,anchor='w').pack(side='left',fill='x',expand=True,padx=(2,12))
        ttk.Button(compact,text='NEW ANALYSIS / Change files',command=self.new_analysis).pack(side='right')
        for r,(name,var) in enumerate((('Reference A',self.ref),('Moving B',self.mov))):
            ttk.Label(files,text=name).grid(row=r,column=0,sticky='w')
            ttk.Entry(files,textvariable=var).grid(row=r,column=1,sticky='ew',padx=5)
            ttk.Button(files,text='Browse...',command=lambda v=var:self.browse(v)).grid(row=r,column=2)
        files.columnconfigure(1,weight=1)
        ttk.Label(files,text='Numerator').grid(row=2,column=0,sticky='w')
        ttk.Entry(files,textvariable=self.num,width=9).grid(row=2,column=1,sticky='w')
        ttk.Label(files,text='Denominator').grid(row=2,column=1,sticky='w',padx=(150,0))
        ttk.Entry(files,textvariable=self.den,width=9).grid(row=2,column=1,sticky='w',padx=(240,0))
        ttk.Button(files,text='Load / Reset',command=self.load).grid(row=2,column=2,sticky='ew')
        ttk.Button(files,text='OPEN SAVED FINAL TXT (no alignment)',command=self.open_saved_final).grid(row=3,column=0,columnspan=3,sticky='ew',pady=(5,0))
        # Keep each stage on its own row, preventing the Confirm button from
        # disappearing outside the right edge on typical Windows displays.
        toolbar=ttk.Frame(root)
        self.toolbar_frame=toolbar
        toolbar.pack(fill='x',pady=(8,3))
        stage1=ttk.Frame(toolbar)
        self.stage1_row=stage1
        stage1.pack(fill='x',pady=2)
        self.searchbtn=ttk.Button(stage1,text='2. Search integer-pixel candidates',command=self.search)
        self.searchbtn.pack(side='left',padx=(0,8))
        self.refinebtn=ttk.Button(stage1,text='3. Refine SELECTED (0.1 px)',command=self.refine,state='disabled')
        self.refinebtn.pack(side='left',padx=5)
        self.batchbtn=ttk.Button(stage1,text='3. Auto-refine ALL remaining (0.1 px)',command=self.refine_all,state='disabled')
        self.batchbtn.pack(side='left',padx=5)

        tools=ttk.Frame(toolbar)
        self.tools_row=tools
        tools.pack(fill='x',pady=2)
        ttk.Button(tools,text='Back to integer candidates',command=self.show_coarse).pack(side='left',padx=(0,5))
        ttk.Button(tools,text='Restore excluded candidates',command=self.restore_candidates).pack(side='left',padx=5)
        ttk.Button(tools,text='Compare 2 XMCD maps',command=self.compare_two).pack(side='left',padx=5)
        ttk.Button(tools,text='Export aligned TXT + PNG',command=self.export).pack(side='left',padx=5)
        ttk.Button(tools,text='NEW ANALYSIS',command=self.new_analysis).pack(side='right',padx=5)

        # An independent, left-aligned action row is always visible even when
        # window width is near its minimum size. Do not append to a wide row.
        finish=ttk.LabelFrame(toolbar,text='4. FINAL XMCD - confirm and save',padding=(8,7))
        self.finish_row=finish
        # Hidden until a subpixel result is available; no large empty action row.
        self.confirmbtn=tk.Button(
            finish,text='CONFIRM FINAL 0.1 px ALIGNMENT  >>',
            command=self.confirm_final,state='disabled',
            bg='#166534',fg='white',activebackground='#15803d',
            activeforeground='white',disabledforeground='#6b7280',
            font=('Arial',11,'bold'),padx=14,pady=6,cursor='hand2'
        )
        self.confirmbtn.pack(side='left',padx=(0,12))
        ttk.Label(finish,text='After refinement: select one candidate, then confirm here. The FINAL XMCD tab opens automatically.',
                  wraplength=470).pack(side='left',fill='x',expand=True)
        split=ttk.Panedwindow(root,orient='horizontal');split.pack(fill='both',expand=True,pady=5)
        self.main_split=split
        left=ttk.Frame(split,width=335);split.add(left,weight=1)
        right=ttk.Frame(split);split.add(right,weight=5)
        # The entire sidebar scrolls. Previously the candidate tree consumed the
        # available height and the lower Display controls were clipped.
        side_canvas=tk.Canvas(left,highlightthickness=0,borderwidth=0)
        side_scroll=ttk.Scrollbar(left,orient='vertical',command=side_canvas.yview)
        side_scroll.pack(side='right',fill='y')
        side_canvas.pack(side='left',fill='both',expand=True)
        side_canvas.configure(yscrollcommand=side_scroll.set)
        sidebar=ttk.Frame(side_canvas)
        side_window=side_canvas.create_window((0,0),window=sidebar,anchor='nw')
        sidebar.bind('<Configure>',lambda e:side_canvas.configure(scrollregion=side_canvas.bbox('all')))
        side_canvas.bind('<Configure>',lambda e:side_canvas.itemconfigure(side_window,width=e.width))
        self.sidebar_canvas=side_canvas
        candidate_frame=ttk.LabelFrame(sidebar,text='3. Choose a candidate',padding=5)
        candidate_frame.pack(fill='x')
        self.tree=ttk.Treeview(candidate_frame,columns=('dx','dy','ncc','sigma','frac','sign'),show='headings',height=9,selectmode='browse')
        for key,width in [('dx',65),('dy',65),('ncc',68),('sigma',52),('frac',50),('sign',44)]:
            self.tree.heading(key,text=key);self.tree.column(key,width=width,anchor='center',stretch=True)
        self.tree.pack(side='left',fill='both',expand=True)
        ttk.Label(candidate_frame, text='Select a candidate, then press Delete to exclude.', wraplength=200).pack(side='bottom', fill='x')
        sc=ttk.Scrollbar(candidate_frame,orient='vertical',command=self.tree.yview);sc.pack(side='right',fill='y');self.tree.configure(yscrollcommand=sc.set)
        self.tree.bind('<<TreeviewSelect>>',self.select)
        # Delete key excludes the highlighted candidate; no right-click menu needed.
        self.tree.bind('<Delete>',self.delete_tree_selected)
        self.tree.bind('<KP_Delete>',self.delete_tree_selected)
        self.tree.bind('<Up>',lambda event:self.move_candidate_selection(-1))
        self.tree.bind('<Down>',lambda event:self.move_candidate_selection(1))
        controls=ttk.LabelFrame(sidebar,text='4. Fine adjustment (pixels)',padding=8);controls.pack(fill='x',pady=8)
        for i,(name,var) in enumerate((('dx (X)',self.dx),('dy (Y)',self.dy))):
            ttk.Label(controls,text=name).grid(row=i,column=0,sticky='w')
            spin=ttk.Spinbox(controls,from_=-10000,to=10000,increment=.1,textvariable=var,width=13)
            spin.grid(row=i,column=1,padx=4)
            spin.bind('<Return>',lambda e:self.redraw())
            spin.bind('<FocusOut>',lambda e:self.redraw())
            ttk.Button(controls,text='-0.1',command=lambda v=var:self.nudge(v,-.1)).grid(row=i,column=2)
            ttk.Button(controls,text='+0.1',command=lambda v=var:self.nudge(v,.1)).grid(row=i,column=3)
        ttk.Button(controls,text='Update comparison',command=self.redraw).grid(row=2,column=0,columnspan=4,sticky='ew',pady=5)
        ttk.Label(controls,text='Positive dx moves B right; positive dy moves B up.',wraplength=315).grid(row=3,column=0,columnspan=4,sticky='w')
        display=ttk.LabelFrame(sidebar,text='Display',padding=8);display.pack(fill='x')
        ttk.Combobox(display,textvariable=self.mode,values=['XMCD difference','Sum (B+A)','Overlay','High-pass overlay'],state='readonly').pack(fill='x')
        ttk.Label(display,text='XMCD subtraction order').pack(anchor='w',pady=(5,0))
        ttk.Combobox(display,textvariable=self.diff_order,values=['A - B','B - A'],state='readonly').pack(fill='x')
        self.diff_order.trace_add('write',lambda *_:(self.update_color(),self.update_final_preview()))
        self.mode.trace_add('write',lambda *_:self.redraw())
        ttk.Label(display,text='XMCD color display (choose No colormap for grayscale)').pack(anchor='w')
        ttk.Combobox(display,textvariable=self.palette,values=['Blue-White-Red (custom)','RdBu_r','bwr','seismic','coolwarm','No colormap (grayscale)'],state='readonly').pack(fill='x')
        ttk.Label(display,text='Color limits (same for every candidate)').pack(anchor='w',pady=(5,0))
        ttk.Combobox(display,textvariable=self.scale_mode,values=['Auto shared (98%)','Manual blue/red'],state='readonly').pack(fill='x')
        lims=ttk.Frame(display);lims.pack(fill='x')
        ttk.Label(lims,text='Blue').pack(side='left')
        ttk.Entry(lims,textvariable=self.blue,width=9).pack(side='left',padx=4)
        ttk.Label(lims,text='Red').pack(side='left')
        ttk.Entry(lims,textvariable=self.red,width=9).pack(side='left',padx=4)
        ttk.Button(display,text='Apply BLUE / RED to candidate images',command=self.apply_manual_color).pack(fill='x',pady=4)
        ttk.Label(display,text='Typing Blue/Red and clicking Apply automatically selects Manual mode. Auto shared ignores those values.',wraplength=315,foreground='#565656').pack(anchor='w')
        final_range=ttk.Frame(display);final_range.pack(fill='x',pady=(4,0))
        ttk.Label(final_range,text='Final PNG Blue (lower)').pack(side='left')
        ttk.Entry(final_range,textvariable=self.final_lower,width=9).pack(side='left',padx=4)
        ttk.Label(final_range,text='Red (upper)').pack(side='left')
        ttk.Entry(final_range,textvariable=self.final_upper,width=9).pack(side='left',padx=4)
        ttk.Button(display,text='Apply FINAL PNG scale to preview',command=self.apply_final_scale).pack(fill='x',pady=(2,5))
        ttk.Label(display,text='Final PNG: Blue-White-Red, manual lower / upper, white invalid areas.',wraplength=315).pack(anchor='w')
        self.palette.trace_add('write',lambda *_:self.update_color())
        self.scale_mode.trace_add('write',lambda *_:self.update_color())
        ttk.Label(display,text='Final export crops to the common valid area after alignment.',wraplength=315).pack(anchor='w',pady=5)
        self.tabs=ttk.Notebook(right);self.tabs.pack(fill='both',expand=True)
        gallery_tab=ttk.Frame(self.tabs)
        detail_tab=ttk.Frame(self.tabs)
        self.tabs.add(gallery_tab,text='XMCD candidate gallery')
        self.tabs.add(detail_tab,text='Selected candidate / detailed comparison')
        final_tab=ttk.Frame(self.tabs)
        self.tabs.add(final_tab,text='FINAL XMCD - save')
        self.final_tab=final_tab
        self.final_panel=ttk.Frame(final_tab,padding=10)
        self.final_panel.pack(fill='both',expand=True)
        self.final_header=ttk.Label(self.final_panel,textvariable=self.final_note,wraplength=1100,font=('Arial',11,'bold'))
        self.final_header.pack(fill='x',pady=(0,6))
        ttk.Label(self.final_panel, textvariable=self.final_mean_display,
                  font=('Arial', 12, 'bold'), foreground='#155e75').pack(anchor='w', pady=(0,8))
        final_controls=ttk.LabelFrame(self.final_panel,text='Final XMCD color scale and export',padding=10)
        final_controls.pack(fill='x',pady=3)
        scale_row=ttk.Frame(final_controls)
        scale_row.pack(fill='x',pady=(0,8))
        ttk.Label(scale_row,text='Blue (lower)').pack(side='left')
        ttk.Entry(scale_row,textvariable=self.final_lower,width=13).pack(side='left',padx=6)
        ttk.Label(scale_row,text='Red (upper)').pack(side='left')
        ttk.Entry(scale_row,textvariable=self.final_upper,width=13).pack(side='left',padx=6)
        ttk.Button(scale_row,text='Apply manual scale',command=self.apply_final_scale).pack(side='left',padx=6)
        ttk.Button(scale_row,text='AUTO (98%)',command=self.auto_fill_final_scale).pack(side='left',padx=6)
        option_row=ttk.Frame(final_controls)
        option_row.pack(fill='x',pady=(0,7))
        ttk.Checkbutton(option_row,text='Show colorbar in figure PNG',variable=self.final_show_colorbar,
                        command=self.update_final_preview).pack(side='left',padx=(0,20))
        ttk.Checkbutton(option_row,text='Also save image ONLY (no border/axes/colorbar)',
                        variable=self.final_save_image_only).pack(side='left')
        ttk.Label(final_controls,
                  text='AUTO (98%) fills Blue / Red using the final cropped XMCD data. Edit either value and click Apply manual scale. The visible Blue / Red values are always used for saving.',
                  wraplength=1150, foreground='#565656').pack(anchor='w', pady=(0,7))
        # Editable text: blank fields are truly omitted from the exported figure.
        text_box=ttk.LabelFrame(final_controls,text='Text in final PNG (leave blank to hide)',padding=5)
        text_box.pack(fill='x',pady=(0,6))
        for row,(name,var) in enumerate((('Title',self.final_title),('Caption (under image)',self.final_caption),
                                         ('X axis',self.final_xlabel),('Y axis',self.final_ylabel),
                                         ('Colorbar caption',self.final_cbar_label))):
            ttk.Label(text_box,text=name).grid(row=row//2,column=(row%2)*2,sticky='w',padx=(3,5),pady=2)
            entry=ttk.Entry(text_box,textvariable=var,width=28)
            entry.grid(row=row//2,column=(row%2)*2+1,sticky='ew',padx=(0,10),pady=2)
            entry.bind('<Return>',lambda e:self.update_final_preview())
        text_box.columnconfigure(1,weight=1)
        text_box.columnconfigure(3,weight=1)
        ttk.Button(text_box,text='Apply text to preview',command=self.update_final_preview).grid(row=3,column=0,columnspan=2,sticky='w',padx=3,pady=(3,0))
        ttk.Button(text_box,text='Back to candidates',command=lambda:self.tabs.select(0)).grid(row=3,column=2,columnspan=2,sticky='e',padx=3,pady=(3,0))
        ttk.Button(final_controls,text='OPEN SAVED FINAL TXT - edit contrast without alignment',command=self.open_saved_final).pack(fill='x',pady=(0,5))
        ttk.Button(final_controls,text='2D FOURIER TRANSFORM (FFT) of final XMCD',command=self.show_fft).pack(fill='x',pady=(0,5))
        ttk.Button(final_controls,text='NEW ANALYSIS  -  select another A / B pair',command=self.new_analysis).pack(fill='x',pady=(0,6))
        # Save button on its OWN row: cannot be pushed offscreen by scale inputs.
        self.final_savebtn=tk.Button(
            final_controls,text='SAVE FINAL XMCD  (PNG + TXT)',
            command=self.save_final,state='disabled',bg='#166534',fg='white',
            activebackground='#15803d',activeforeground='white',
            font=('Arial',12,'bold'),padx=16,pady=10,cursor='hand2'
        )
        self.final_savebtn.pack(side='top',fill='x',pady=(0,2))
        self.final_fig=Figure(figsize=(8,5),dpi=100)
        self.final_ax=self.final_fig.add_subplot(111)
        self.final_canvas=FigureCanvasTkAgg(self.final_fig,master=self.final_panel)
        self.final_canvas.get_tk_widget().pack(fill='both',expand=True)
        self.final_canvas.get_tk_widget().bind('<Configure>',self._final_canvas_resized,add='+')
        fft_tab=ttk.Frame(self.tabs)
        self.tabs.add(fft_tab,text='2D FFT - final XMCD')
        fft_controls=ttk.Frame(fft_tab,padding=8)
        fft_controls.pack(fill='x')
        fft_row1=ttk.Frame(fft_controls)
        fft_row1.pack(fill='x',pady=(0,4))
        ttk.Checkbutton(fft_row1,text='Hann window (reduce edge artifacts)',
                        variable=self.fft_hann).pack(side='left',padx=(0,10))
        ttk.Button(fft_row1,text='COMPUTE / REFRESH FFT',command=self.show_fft).pack(side='left',padx=5)
        ttk.Label(fft_row1,text='Display').pack(side='left',padx=(12,3))
        fft_mode=ttk.Combobox(fft_row1,textvariable=self.fft_display_mode,
                             values=['Linear amplitude','Log amplitude','Log power'],
                             state='readonly',width=17)
        fft_mode.pack(side='left',padx=3)
        ttk.Label(fft_row1,text='Colormap').pack(side='left',padx=(12,3))
        fft_cmap=ttk.Combobox(fft_row1,textvariable=self.fft_colormap,
                             values=['gray','inferno','viridis','magma','plasma','cividis'],
                             state='readonly',width=12)
        fft_cmap.pack(side='left',padx=3)
        fft_title_row=ttk.Frame(fft_controls)
        fft_title_row.pack(fill='x',pady=(0,4))
        ttk.Label(fft_title_row,text='FFT image title (blank = no title)').pack(side='left',padx=(0,5))
        fft_title_entry=ttk.Entry(fft_title_row,textvariable=self.fft_title,width=42)
        fft_title_entry.pack(side='left',fill='x',expand=True,padx=3)
        fft_title_entry.bind('<Return>',lambda _e:self.update_fft_plot())
        ttk.Button(fft_title_row,text='Apply title',command=self.update_fft_plot).pack(side='left',padx=5)
        fft_row2=ttk.Frame(fft_controls)
        fft_row2.pack(fill='x')
        ttk.Label(fft_row2,text='Display max').pack(side='left',padx=(0,3))
        ttk.Entry(fft_row2,textvariable=self.fft_vmax,width=14).pack(side='left',padx=3)
        ttk.Button(fft_row2,text='Apply contrast',command=self.update_fft_plot).pack(side='left',padx=4)
        ttk.Button(fft_row2,text='AUTO contrast (99.5%)',command=self.auto_fft_contrast).pack(side='left',padx=4)
        ttk.Button(fft_row2,text='SAVE FFT PNG + TXT',command=self.save_fft).pack(side='right',padx=5)
        # Change display/colormap without rerunning alignment or FFT.
        fft_mode.bind('<<ComboboxSelected>>',lambda _e:self.auto_fft_contrast())
        fft_cmap.bind('<<ComboboxSelected>>',lambda _e:self.update_fft_plot())
        ttk.Label(fft_tab,textvariable=self.fft_note,wraplength=1200).pack(fill='x',padx=10,pady=(0,3))
        self.fft_fig=Figure(figsize=(9,6),dpi=100)
        self.fft_canvas=FigureCanvasTkAgg(self.fft_fig,master=fft_tab)
        self.fft_canvas.get_tk_widget().pack(fill='both',expand=True)
        self.fft_tab=fft_tab
        # Bulk exclusion controls are inside the gallery, away from the wide top toolbar.
        bulkbar=ttk.Frame(gallery_tab,padding=(6,5))
        bulkbar.pack(side='top',fill='x')
        self.exclude_count=tk.StringVar(value='Exclude checked: 0')
        ttk.Button(bulkbar,text='Select ALL for exclusion',command=self.select_all_exclude).pack(side='left',padx=3)
        ttk.Button(bulkbar,text='Clear exclusion checks',command=self.clear_exclude_checks).pack(side='left',padx=3)
        ttk.Button(bulkbar,text='EXCLUDE CHECKED',command=self.exclude_checked).pack(side='left',padx=8)
        ttk.Label(bulkbar,textvariable=self.exclude_count).pack(side='left',padx=6)
        self.gallery_outer=tk.Canvas(gallery_tab,highlightthickness=0)
        gallery_scroll=ttk.Scrollbar(gallery_tab,orient='vertical',command=self.gallery_outer.yview)
        gallery_scroll.pack(side='right',fill='y')
        self.gallery_outer.pack(side='left',fill='both',expand=True)
        self.gallery_outer.configure(yscrollcommand=gallery_scroll.set)
        self.gallery_frame=ttk.Frame(self.gallery_outer)
        self.gallery_window=self.gallery_outer.create_window((0,0),window=self.gallery_frame,anchor='nw')
        self.gallery_frame.bind('<Configure>',lambda e:self.gallery_outer.configure(scrollregion=self.gallery_outer.bbox('all')))
        self.gallery_outer.bind('<Configure>',lambda e:self.gallery_outer.itemconfigure(self.gallery_window,width=e.width))
        self.gallery_info=ttk.Label(self.gallery_frame,text='Load images, then click Automatic search to display candidate XMCD maps.')
        self.gallery_info.pack(pady=20)
        self.fig=Figure(figsize=(12,8),dpi=95,layout='constrained')
        self.axes=self.fig.subplots(2,2)
        self.canvas=FigureCanvasTkAgg(self.fig,master=detail_tab)
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        ttk.Label(root,textvariable=self.status,wraplength=1300).pack(fill='x',pady=3)
        self.tabs.bind('<<NotebookTabChanged>>',self._on_tab_changed,add='+')
        self.redraw()
        self._refresh_workspace_layout()

    def _refresh_workspace_layout(self):
        """Use available screen space for XMCD images, not file browsers."""
        final_view = self.tabs.select() == str(self.final_tab)
        if final_view:
            self.files_frame.pack_forget()
            self.compact_files_frame.pack_forget()
            self.toolbar_frame.pack_forget()
            return
        if self.a is None or self.b is None:
            self.compact_files_frame.pack_forget()
            if not self.files_frame.winfo_manager():
                self.files_frame.pack(fill='x',before=self.main_split)
        else:
            self.files_frame.pack_forget()
            self.loaded_files_note.set(
                'Loaded: A = ' + Path(self.ref.get()).name +
                '    |    B = ' + Path(self.mov.get()).name
            )
            if not self.compact_files_frame.winfo_manager():
                self.compact_files_frame.pack(fill='x',before=self.main_split)
        if not self.toolbar_frame.winfo_manager():
            self.toolbar_frame.pack(fill='x',pady=(5,2),before=self.main_split)
        # The final action appears only when meaningful.
        if self.stage in ('refined','batch'):
            if not self.finish_row.winfo_manager():
                self.finish_row.pack(fill='x',pady=(2,2))
        else:
            self.finish_row.pack_forget()

    def _on_tab_changed(self,event=None):
        self._refresh_workspace_layout()

    def new_analysis(self):
        """Clear the current analysis and return to choosing a fresh image pair.

        Existing exported PNG/TXT files on disk are never touched.
        """
        if self.searchbtn.instate(['disabled']):
            messagebox.showinfo('Analysis in progress',
                                'Finish the current search before starting a new analysis.')
            return
        self.tabs.select(0)
        self.a=self.b=None
        self._refresh_workspace_layout()
        self.ref.set('')
        self.mov.set('')
        self.results=[]
        self.coarse_results=[]
        self.refined_results=[]
        self.batch_results=[]
        self.stage='idle'
        self.hidden_candidates.clear()
        self.compare_selected.clear()
        self.compare_vars.clear()
        self.exclude_selected.clear()
        self.exclude_vars.clear()
        self.exclude_count.set('Exclude checked: 0')
        self.tree.delete(*self.tree.get_children())
        self.clear_gallery()
        self.dx.set(0.0)
        self.dy.set(0.0)
        self.refinebtn.configure(state='disabled')
        self.batchbtn.configure(state='disabled')
        self.confirmbtn.configure(state='disabled')
        self.final_savebtn.configure(state='disabled')
        self.final_confirmed=False
        self.final_dxdy=None
        self.final_selected_idx=None
        self.reopened_final=None
        self.fft_data=None
        self.fft_vmax.set('')
        self.fft_note.set('Confirm final alignment or open a saved final TXT, then compute FFT.')
        self.fft_fig.clear()
        self.fft_canvas.draw_idle()
        self.final_note.set('Select and refine a new A / B pair before saving.')
        self.final_mean_display.set('Mean XMCD intensity: --')
        self.redraw()
        self.status.set('NEW ANALYSIS: Choose the new Reference A and Moving B files, then click Load / Reset.')
        self.update_idletasks()
        self.sidebar_canvas.yview_moveto(0)

    def browse(self,var):
        p=filedialog.askopenfilename(filetypes=[('Text files','*.txt'),('All files','*.*')])
        if p: var.set(p)

    def load(self):
        try:
            if not self.ref.get() or not self.mov.get():
                raise ValueError('Choose both input files')
            a=load_data(self.ref.get(),self.num.get(),self.den.get())
            b=load_data(self.mov.get(),self.num.get(),self.den.get())
            if a['z'].shape!=b['z'].shape or not np.allclose(a['x'],b['x'],rtol=0,atol=1e-6) or not np.allclose(a['y'],b['y'],rtol=0,atol=1e-6):
                raise ValueError('X/Y grids differ. Both images must use identical coordinates.')
            self.a,self.b=a,b
            self.reopened_final=None
            self.results=[]
            self.coarse_results=[]
            self.refined_results=[]
            self.final_savebtn.configure(state='disabled')
            self.confirmbtn.configure(state='disabled')
            self.final_confirmed=False
            self.final_mean_display.set('Mean XMCD intensity: --')
            self.batch_results=[]
            self.stage='idle'
            self.refinebtn.configure(state='disabled')
            self.batchbtn.configure(state='disabled')
            self.hidden_candidates.clear()
            self.tree.delete(*self.tree.get_children())
            self.clear_gallery()
            self.dx.set(0);self.dy.set(0)
            rx,ry=automatic_search_limits(a['z'].shape)
            self.status.set(f'Loaded {a["z"].shape[1]} x {a["z"].shape[0]} image. Automatic search will cover X +/-{rx}, Y +/-{ry} px.')
            self.redraw()
            self._refresh_workspace_layout()
        except Exception as e: messagebox.showerror('Load error',str(e))

    def search(self):
        if self.a is None:
            messagebox.showinfo('Load first','Load two files before searching');return
        self.searchbtn.configure(state='disabled')
        a,b=self.a['z'].copy(),self.b['z'].copy()
        rx,ry=automatic_search_limits(a.shape)
        self.status.set(f'Stage 1: searching ALL integer offsets in X +/-{rx}, Y +/-{ry} px; collecting short- and long-range matches...')
        def worker():
            try:self.q.put(('coarse',find_candidates(a,b)))
            except Exception as e:self.q.put(('error',str(e)))
        threading.Thread(target=worker,daemon=True).start()

    def show_results(self,items,stage,selected=None):
        self.results=list(items)
        self.stage=stage
        self.final_confirmed=False
        self.final_savebtn.configure(state='disabled')
        self.confirmbtn.configure(state='normal' if stage in ('refined','batch') else 'disabled')
        self.hidden_candidates.clear()
        self.compare_selected.clear()
        self.compare_vars.clear()
        self.exclude_selected.clear()
        self.exclude_vars.clear()
        self.exclude_count.set("Exclude checked: 0")
        self.tree.delete(*self.tree.get_children())
        for i,c in enumerate(self.results):
            self.tree.insert('', 'end', iid=str(i),values=(f"{c['dx']:+.1f}",f"{c['dy']:+.1f}",f"{c['ncc']:+.3f}",c['sigma'],f"{c['fraction']:.2f}",'+' if c['sign']==1 else '-'))
        if self.results:
            index=0 if selected is None else selected
            self.tree.selection_set(str(index))
            self.tree.see(str(index))
            self.select()
        self.make_gallery()
        self.refinebtn.configure(state='normal' if stage=='integer' else 'disabled')
        self.batchbtn.configure(state='normal' if stage=='integer' else 'disabled')
        self.tabs.select(0)
        self._refresh_workspace_layout()

    def show_coarse(self):
        if not self.coarse_results:
            messagebox.showinfo('No integer candidates','Run Stage 1 first.')
            return
        self.show_results(self.coarse_results,'integer')
        self.status.set('Stage 1: choose a coarse candidate visually, then click Refine SELECTED candidate.')

    def refine(self):
        if self.stage!='integer' or not self.tree.selection():
            messagebox.showinfo('Select first','Choose an integer-pixel candidate from the gallery or list.')
            return
        idx=int(self.tree.selection()[0])
        if idx in self.hidden_candidates:
            messagebox.showinfo('Excluded','Choose a visible candidate.')
            return
        chosen=self.results[idx].copy()
        self.refinebtn.configure(state='disabled')
        self.searchbtn.configure(state='disabled')
        self.status.set(f'Stage 2: refining selected dx={chosen["dx"]:+.0f}, dy={chosen["dy"]:+.0f} px at 0.1 px resolution...')
        a,b=self.a['z'].copy(),self.b['z'].copy()
        def worker():
            try:self.q.put(('refined',refine_candidate(a,b,chosen)))
            except Exception as e:self.q.put(('error',str(e)))
        threading.Thread(target=worker,daemon=True).start()

    def refine_all(self):
        """Refine every nonexcluded integer candidate automatically; no visual 0.1px selection."""
        if self.stage != 'integer' or self.a is None:
            messagebox.showinfo('Run coarse search', 'Run Stage 1 and exclude obviously wrong candidates first.')
            return
        kept=[dict(c) for i,c in enumerate(self.results) if i not in self.hidden_candidates]
        if not kept:
            messagebox.showinfo('No candidates', 'Restore some candidates before refining.')
            return
        self.searchbtn.configure(state='disabled')
        self.refinebtn.configure(state='disabled')
        self.batchbtn.configure(state='disabled')
        self.status.set(f'Stage 2: automatically refining {len(kept)} remaining candidates to 0.1 px. This can take some time.')
        a,b=self.a['z'].copy(),self.b['z'].copy()
        def worker():
            results=[]
            for i,c in enumerate(kept):
                try:
                    best,_=refine_candidate(a,b,c)
                    best['parent_dx']=c['dx'];best['parent_dy']=c['dy']
                    best['coarse_ncc']=c['ncc']
                    results.append(best)
                    self.q.put(('batch_progress',(i+1,len(kept))))
                except Exception as e:
                    self.q.put(('batch_progress',(i+1,len(kept))))
                    self.q.put(('batch_warning',f'Candidate at ({c["dx"]:+.0f},{c["dy"]:+.0f}) skipped: {e}'))
            self.q.put(('batch_done',results))
        threading.Thread(target=worker,daemon=True).start()

    def poll(self):
        try:
            while True:
                typ,val=self.q.get_nowait()
                self.searchbtn.configure(state='normal')
                if typ=='error':
                    self.refinebtn.configure(state='normal' if self.stage=='integer' else 'disabled')
                    self.batchbtn.configure(state='normal' if self.stage=='integer' else 'disabled')
                    messagebox.showerror('Search failed',val)
                    self.status.set('Search failed')
                elif typ=='batch_progress':
                    n,total=val
                    self.status.set(f'Automatic 0.1 px refinement: {n}/{total} integer candidates evaluated...')
                elif typ=='batch_warning':
                    print(val)
                elif typ=='batch_done':
                    if not val:
                        self.batchbtn.configure(state='normal')
                        self.refinebtn.configure(state='normal')
                        messagebox.showwarning('Refinement failed','None of the remaining candidates could be refined.')
                        self.status.set('Batch refinement found no valid candidates.')
                        continue
                    # Each candidate uses its own template and sigma, so its NCC is NOT
                    # a calibrated global confidence or a directly comparable score.
                    self.batch_results=sorted(val,key=lambda c:abs(c['ncc']),reverse=True)
                    self.refined_results=self.batch_results
                    self.show_results(self.batch_results,'batch',0)
                    self.dx.set(self.batch_results[0]['dx'])
                    self.dy.set(self.batch_results[0]['dy'])
                    self.redraw()
                    self.status.set(f'Automatic refinement finished: {len(val)} results. Each map is the best 0.1 px solution around one integer candidate. NCC scores use different templates; ranking is indicative, NOT a definitive best alignment. Compare XMCD and SUM.')
                elif typ=='coarse':
                    self.coarse_results=sorted(val,key=lambda x:abs(x['ncc']),reverse=True)
                    self.show_results(self.coarse_results,'integer',0)
                    rx,ry=automatic_search_limits(self.a['z'].shape)
                    self.status.set(f'Stage 1 complete (X +/-{rx}, Y +/-{ry} px). Compare visually; candidates from several displacement sizes are retained. Select one for 0.1 px refinement.')
                elif typ=='refined':
                    best,all_scores=val
                    # Display the optimal refined result and nearby subpixel alternatives for visual comparison.
                    neighbors=sorted(all_scores,key=lambda r:(r['dx']-best['dx'])**2+(r['dy']-best['dy'])**2)
                    unique=[best]
                    seen={(best['dx'],best['dy'])}
                    for item in neighbors:
                        key=(item['dx'],item['dy'])
                        if key not in seen and len(unique)<9:
                            unique.append(item);seen.add(key)
                    self.refined_results=unique
                    self.show_results(unique,'refined',0)
                    self.dx.set(best['dx']);self.dy.set(best['dy']);self.redraw()
                    self.status.set(f'Stage 2 finished. Best: dx={best["dx"]:+.1f}, dy={best["dy"]:+.1f} px, NCC={best["ncc"]:+.4f}. XMCD maps shown; inspect, adjust, then export TXT.')
        except queue.Empty:pass
        self.after(100,self.poll)

    def select(self,event=None):
        # Tk may dispatch a delayed selection event after Confirm; do not
        # revoke a confirmed image unless the candidate really changed.
        selected=self.tree.selection()
        selected_idx=int(selected[0]) if selected else None
        if self.final_confirmed and selected_idx!=self.final_selected_idx:
            self.final_confirmed=False
            self.final_savebtn.configure(state='disabled')
            self.final_note.set('Selection changed. Confirm the final alignment again before saving.')
        ids=self.tree.selection()
        if ids and int(ids[0]) not in self.hidden_candidates:
            c=self.results[int(ids[0])]
            self.dx.set(c['dx']);self.dy.set(c['dy']);self.redraw()
            self.highlight_gallery()

    def nudge(self,var,delta):
        if self.final_confirmed:
            self.final_confirmed=False
            self.final_savebtn.configure(state='disabled')
        try:var.set(round(float(var.get())+delta,2));self.redraw()
        except Exception:pass

    def arrays(self):
        dx,dy=float(self.dx.get()),float(self.dy.get())
        a=self.a['z'];b=self.b['z']
        shifted=shift_image(b,dx,dy)
        # Invalid input pixels must not be treated as measured data.
        validity=shift_image(self.b['good'].astype(float),dx,dy)
        shifted[validity<.999]=np.nan
        shifted[~self.a['good']]=np.nan
        return a,b,shifted

    def xmcd(self, a, shifted):
        return (a-shifted) if self.diff_order.get()=='A - B' else (shifted-a)

    def redraw(self):
        for ax in self.axes.flat:ax.clear()
        if self.a is None:
            self.axes[0,0].text(.5,.5,'Load reference and moving TXT files',ha='center',va='center',transform=self.axes[0,0].transAxes)
            for ax in self.axes.flat:ax.set_axis_off()
            self.canvas.draw_idle();return
        try:
            a,b,shifted=self.arrays()
            finite=np.r_[a[np.isfinite(a)],b[np.isfinite(b)]]
            lo,hi=np.percentile(finite,[2,98])
            ax=self.axes.flat
            ax[0].imshow(a,origin='lower',cmap='gray',vmin=lo,vmax=hi)
            ax[0].set_title('Reference A')
            ax[1].imshow(b,origin='lower',cmap='gray',vmin=lo,vmax=hi)
            ax[1].set_title('Moving B (original)')
            ax[2].imshow(shifted,origin='lower',cmap='gray',vmin=lo,vmax=hi)
            ax[2].set_title(f'Moving B shifted: dx={self.dx.get():+.1f}, dy={self.dy.get():+.1f} px')
            mode=self.mode.get()
            if mode=='XMCD difference':
                result=self.xmcd(a,shifted)
                vmin,vmax=self.limits()
                ax[3].imshow(result,origin='lower',cmap=self.cmap(),norm=Normalize(vmin=vmin,vmax=vmax,clip=True))
            elif mode=='Sum (B+A)':
                ax[3].imshow(shifted+a,origin='lower',cmap='gray')
            elif mode=='Overlay':
                ax[3].imshow(a,origin='lower',cmap='Reds',alpha=.65,vmin=lo,vmax=hi)
                ax[3].imshow(shifted,origin='lower',cmap='Blues',alpha=.45,vmin=lo,vmax=hi)
            else:
                ah=hp(a,20);bh=hp(clean(shifted),20)
                ax[3].imshow(ah,origin='lower',cmap='Reds',alpha=.65,vmin=-2,vmax=2)
                ax[3].imshow(bh,origin='lower',cmap='Blues',alpha=.45,vmin=-2,vmax=2)
            ax[3].set_title(f'XMCD difference ({self.diff_order.get()})' if mode=='XMCD difference' else mode)
            for axes in ax:axes.set_xticks([]);axes.set_yticks([])
            self.canvas.draw_idle()
        except Exception as e:self.status.set(f'Display error: {e}')

    @staticmethod
    def blue_white_red_cmap():
        """Strong blue-white-red diverging map with white at zero and white for NaN."""
        base=colormaps['bwr']
        cmap=LinearSegmentedColormap.from_list(
            'blue_white_red',
            [base(0.0), (1.0, 1.0, 1.0, 1.0), base(1.0)],
            N=257
        )
        cmap.set_bad((1.0,1.0,1.0,1.0))
        return cmap

    def cmap(self):
        name=self.palette.get()
        if name=='Blue-White-Red (custom)':
            cmap=self.blue_white_red_cmap()
        elif name=='No colormap (grayscale)':
            cmap=colormaps['gray'].copy()
            cmap.set_bad((1.0,1.0,1.0,1.0))
        else:
            cmap=colormaps[name].copy()
            cmap.set_bad((1.0,1.0,1.0,1.0))
        return cmap

    def limits(self):
        if self.scale_mode.get()=='Manual blue/red':
            low,high=float(self.blue.get()),float(self.red.get())
            if low>=high: raise ValueError('Blue limit must be smaller than red limit')
            return low,high
        if self.gallery_data and any(i not in self.hidden_candidates and np.isfinite(d).any() for i,d in enumerate(self.gallery_data)):
            values=np.concatenate([d[np.isfinite(d)] for i,d in enumerate(self.gallery_data) if i not in self.hidden_candidates and np.isfinite(d).any()])
        elif self.a is not None:
            a,_,b=self.arrays()
            values=self.xmcd(a,b).ravel()
            values=values[np.isfinite(values)]
        else:return -.1,.1
        scale=float(np.percentile(np.abs(values),98)) if values.size else .1
        scale=max(scale,1e-9)
        return -scale,scale

    def apply_manual_color(self):
        """Blue/Red Apply implies a manual range; otherwise Auto ignores input."""
        try:
            low,high=float(self.blue.get()),float(self.red.get())
            if not (np.isfinite(low) and np.isfinite(high) and low<high):
                raise ValueError('Blue must be smaller than Red, and both must be finite numbers.')
            self.scale_mode.set('Manual blue/red')
            self.update_color()
            self.status.set(f'Candidate scale: Manual, Blue={low:g}, Red={high:g}. '
                            'Final PNG uses separate Blue/Red limits.')
        except Exception as e:
            messagebox.showerror('Invalid color limits',str(e))

    def _get_final_limits(self, diff=None):
        """The displayed Blue / Red entries are the single source of truth."""
        low=float(self.final_lower.get())
        high=float(self.final_upper.get())
        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ValueError('Set finite limits with Blue (lower) < Red (upper).')
        return low,high

    @staticmethod
    def _auto_final_limits(diff, percentile=98):
        values=np.asarray(diff,dtype=float)
        values=values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError('No valid XMCD pixels for automatic scaling.')
        half=max(float(np.percentile(np.abs(values),percentile)),1e-12)
        return -half,half

    def auto_fill_final_scale(self):
        """Compute AUTO range, fill editable entries, and refresh the final view."""
        if not self.final_confirmed or self.final_dxdy is None:
            messagebox.showinfo('Confirm alignment first',
                                'Confirm the final alignment before using AUTO (98%).')
            return
        try:
            dx,dy=self.final_dxdy
            _a,_b,diff,_sum,_x,_y=self._final_cropped_arrays(dx,dy)
            low,high=self._auto_final_limits(diff)
            self.final_lower.set(low)
            self.final_upper.set(high)
            self.final_limits_user_set=True
            self.update_final_preview()
            self.status.set(f'AUTO (98%) filled Blue={low:.6g}, Red={high:.6g}. Values remain editable.')
        except Exception as exc:
            messagebox.showerror('Automatic scale failed',str(exc))

    def apply_final_scale(self):
        """Use manually edited Blue / Red values to update final view."""
        try:
            low,high=self._get_final_limits()
            self.final_limits_user_set=True
            if self.final_confirmed:
                self.tabs.select(self.final_tab)
                self.update_final_preview()
            else:
                self.status.set(f'Final PNG limits: Blue={low:g}, Red={high:g}.')
        except Exception as exc:
            messagebox.showerror('Invalid final scale',str(exc))

    def update_color(self):
        if self.a is None:return
        try:
            self.redraw()
            self.paint_gallery()
        except Exception as e:self.status.set(f'Color scale error: {e}')

    def clear_gallery(self):
        for widget in self.gallery_frame.winfo_children():widget.destroy()
        self.gallery_items=[]
        self.gallery_axes=[]
        self.gallery_data=[]
        self.gallery_sums=[]
        self.compare_vars.clear()
        self.exclude_vars.clear()
        self.exclude_selected.clear()
        self.exclude_count.set("Exclude checked: 0")

    def make_gallery(self):
        self.clear_gallery()
        if not self.results:return
        self.gallery_info=ttk.Label(self.gallery_frame,text=f'{self.stage.upper()} XMCD + SUM candidates ({self.diff_order.get()}). Tick Exclude on multiple cards, then click EXCLUDE CHECKED. Compare checkboxes are separate.')
        self.gallery_info.grid(row=0,column=0,columnspan=3,sticky='w',padx=8,pady=8)
        # The 18 configurations can lead to identical offsets; display each to preserve its provenance.
        for i,c in enumerate(self.results):
            shifted=shift_image(self.b['z'],c['dx'],c['dy'])
            valid=shift_image(self.b['good'].astype(float),c['dx'],c['dy'])
            shifted[valid<.999]=np.nan
            shifted[~self.a['good']]=np.nan
            self.gallery_data.append(shifted-self.a['z'])
            self.gallery_sums.append(shifted+self.a['z'])
            tile=ttk.Frame(self.gallery_frame,padding=4)
            tile.grid(row=1+i//3,column=i%3,sticky='nsew',padx=3,pady=3)
            head=ttk.Frame(tile);head.pack(fill='x')
            ttk.Label(head,text=f'Candidate #{i+1}',font=('Arial',9,'bold')).pack(side='left')
            ttk.Button(head,text='X',width=3,command=lambda index=i:self.exclude_candidate(index)).pack(side='right')
            exclude_var=tk.BooleanVar(value=False)
            self.exclude_vars[i]=exclude_var
            ttk.Checkbutton(head,text='Exclude',variable=exclude_var,command=lambda index=i:self.toggle_exclude_check(index)).pack(side='right',padx=5)
            checked=tk.BooleanVar(value=i in self.compare_selected)
            self.compare_vars[i]=checked
            ttk.Checkbutton(head,text='Compare',variable=checked,command=lambda index=i:self.toggle_compare(index)).pack(side='right',padx=5)
            fig=Figure(figsize=(3.2,4.45),dpi=90)
            ax=fig.add_axes([.035,.535,.93,.40])
            ax_sum=fig.add_axes([.035,.055,.93,.40])
            cv=FigureCanvasTkAgg(fig,master=tile)
            cv.get_tk_widget().pack(fill='both',expand=True)
            label=ttk.Label(tile,text='',anchor='center')
            label.pack(fill='x')
            def pick(event,index=i):
                if event.button==1:self.choose_gallery(index)
            cv.mpl_connect('button_press_event',pick)
            label.bind('<Button-1>',lambda e,index=i:self.choose_gallery(index))
            self.gallery_items.append((fig,ax,cv,label,tile))
            self.gallery_axes.append(ax_sum)
        for i in range(3):self.gallery_frame.columnconfigure(i,weight=1)
        self.paint_gallery()

    def paint_gallery(self):
        if not self.gallery_items:return
        low,high=self.limits()
        cm=self.cmap()
        if hasattr(self,'gallery_info') and self.gallery_info.winfo_exists():
            self.gallery_info.configure(text=f'{self.stage.upper()} XMCD ({self.diff_order.get()}) | tick Compare on 2 cards, then click Compare 2 XMCD maps | visible {len(self.results)-len(self.hidden_candidates)}/{len(self.results)} | tick Exclude and press EXCLUDE CHECKED | color display: {self.palette.get()}')
        selected=self.tree.selection()
        sel=int(selected[0]) if selected else -1
        sumvalues=[d[np.isfinite(d)] for j,d in enumerate(self.gallery_sums) if j not in self.hidden_candidates and np.isfinite(d).any()]
        if sumvalues:
            sumlo,sumhi=np.percentile(np.concatenate(sumvalues),[2,98])
            if sumlo>=sumhi:sumhi=sumlo+1e-9
        else:sumlo,sumhi=0,1
        for i,(fig,ax,cv,label,tile) in enumerate(self.gallery_items):
            if i in self.hidden_candidates:continue
            c=self.results[i]
            ax.clear()
            ax.imshow((-self.gallery_data[i] if self.diff_order.get()=='A - B' else self.gallery_data[i]),origin='lower',cmap=cm,norm=Normalize(vmin=low,vmax=high,clip=True),interpolation='nearest')
            ax.set_xticks([]);ax.set_yticks([])
            ax.set_title(f'XMCD #{i+1}  dx={c["dx"]:+.1f}  dy={c["dy"]:+.1f}',fontsize=9,color='darkblue' if i==sel else 'black',fontweight='bold' if i==sel else 'normal')
            ax_sum=self.gallery_axes[i]
            ax_sum.clear()
            ax_sum.imshow(self.gallery_sums[i],origin='lower',cmap='gray',vmin=sumlo,vmax=sumhi,interpolation='nearest')
            ax_sum.set_xticks([]);ax_sum.set_yticks([])
            ax_sum.set_title('SUM (A + shifted B)',fontsize=9)
            label.configure(text=f'NCC={c["ncc"]:+.3f} | sigma={c["sigma"]} | frac={c["fraction"]:.2f} | sign={c["sign"]:+d}' + (' | refined automatically' if self.stage=='batch' else ''))
            cv.draw_idle()
        self.status.set(f'Candidate gallery: {len(self.results)-len(self.hidden_candidates)} visible maps, common color range [{low:.5g}, {high:.5g}].')

    def highlight_gallery(self):
        if not self.gallery_items:return
        selected=self.tree.selection()
        sel=int(selected[0]) if selected else -1
        for i,(_,ax,cv,_,_) in enumerate(self.gallery_items):
            if i in self.hidden_candidates:continue
            ax.title.set_color('darkblue' if i==sel else 'black')
            ax.title.set_fontweight('bold' if i==sel else 'normal')
            cv.draw_idle()

    def choose_gallery(self,index):
        if index in self.hidden_candidates:return
        self.tree.selection_set(str(index))
        self.tree.see(str(index))
        self.tree.focus(str(index))
        self.tree.focus_set()  # Delete works after clicking a gallery image too.
        self.select()
        if self.stage=='refined':self.tabs.select(1)

    def _update_exclude_counter(self):
        self.exclude_count.set(f'Exclude checked: {len(self.exclude_selected)}')

    def toggle_exclude_check(self,index):
        if index in self.hidden_candidates:
            self.exclude_selected.discard(index)
            return
        if self.exclude_vars[index].get():
            self.exclude_selected.add(index)
        else:
            self.exclude_selected.discard(index)
        self._update_exclude_counter()

    def select_all_exclude(self):
        self.exclude_selected={i for i in range(len(self.results)) if i not in self.hidden_candidates}
        for i,var in self.exclude_vars.items():
            var.set(i in self.exclude_selected)
        self._update_exclude_counter()

    def clear_exclude_checks(self):
        self.exclude_selected.clear()
        for var in self.exclude_vars.values():
            var.set(False)
        self._update_exclude_counter()

    def exclude_checked(self):
        """Exclude only currently ticked, visible cards; protect against mass deletion."""
        visible = [i for i in range(len(self.results)) if i not in self.hidden_candidates]
        # Read the live checkbox variables rather than relying on a cached set.
        indices = [i for i in visible if i in self.exclude_vars and self.exclude_vars[i].get()]
        if not indices:
            self.clear_exclude_checks()
            messagebox.showinfo('No candidates checked',
                                'Tick Exclude on the specific candidate cards to remove.')
            return
        if len(indices) == len(visible):
            messagebox.showwarning('All candidates selected',
                'All remaining candidates are checked. Nothing was deleted.\n\n'
                'Uncheck at least one candidate you want to keep, then try again.')
            return
        if len(indices) >= max(3, (len(visible) + 1) // 2):
            if not messagebox.askyesno('Confirm bulk exclusion',
                    f'Exclude {len(indices)} of {len(visible)} visible candidates?\n\n'
                    f'{len(visible)-len(indices)} candidate(s) will remain.\n'
                    'You can restore excluded candidates later.'):
                return
        self.hidden_candidates.update(indices)
        for i in indices:
            self.compare_selected.discard(i)
            if i in self.compare_vars:
                self.compare_vars[i].set(False)
            if self.tree.exists(str(i)):
                self.tree.delete(str(i))
            if i < len(self.gallery_items):
                self.gallery_items[i][4].grid_remove()
        self.clear_exclude_checks()
        self._regrid_visible_gallery()
        self.paint_gallery()
        self.status.set(f'Excluded {len(indices)} checked candidate(s); '
                        f'{len(visible)-len(indices)} remain. Restore excluded candidates to undo.')

    def _regrid_visible_gallery(self):
        for j,i in enumerate(i for i in range(len(self.results)) if i not in self.hidden_candidates):
            if i<len(self.gallery_items):
                self.gallery_items[i][4].grid(row=1+j//3,column=j%3,sticky='nsew',padx=3,pady=3)

    def toggle_compare(self,index):
        if index in self.hidden_candidates:return
        if self.compare_vars[index].get():
            if len(self.compare_selected)>=2:
                self.compare_vars[index].set(False)
                messagebox.showinfo('Compare two','Select only two candidates. Uncheck one first.')
                return
            self.compare_selected.add(index)
        else:
            self.compare_selected.discard(index)
        self.status.set(f'{len(self.compare_selected)}/2 candidates marked for comparison. Click Compare 2 XMCD maps.')

    def compare_two(self):
        selected=sorted(i for i in self.compare_selected if i not in self.hidden_candidates)
        if len(selected)!=2:
            messagebox.showinfo('Choose two','Tick Compare on exactly two XMCD candidate cards first.')
            return
        lo,hi=self.limits()
        cmap=self.cmap()
        norm=Normalize(vmin=lo,vmax=hi,clip=True)
        sign=-1 if self.diff_order.get()=='A - B' else 1
        popup=tk.Toplevel(self)
        popup.title(f'XMCD side-by-side: #{selected[0]+1} vs #{selected[1]+1}')
        popup.geometry('1250x640')
        popup.minsize(800,460)
        popup.transient(self)
        fig=Figure(figsize=(12.5,5.5),dpi=100,layout='constrained')
        axes=fig.subplots(1,2,sharex=True,sharey=True)
        for ax,i in zip(axes,selected):
            c=self.results[i]
            data=sign*self.gallery_data[i]
            ax.imshow(data,origin='lower',cmap=cmap,norm=norm,interpolation='nearest')
            ax.set_title(f'Candidate #{i+1} | dx={c["dx"]:+.1f}, dy={c["dy"]:+.1f} px\nNCC={c["ncc"]:+.3f}, sigma={c["sigma"]}, fraction={c["fraction"]:.2f}',fontsize=11)
            ax.set_xlabel('X (pixels)')
            ax.set_ylabel('Y (pixels)')
        from matplotlib.cm import ScalarMappable
        fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=list(axes),shrink=.78,label=f'XMCD ({self.diff_order.get()})')
        canvas=FigureCanvasTkAgg(fig,master=popup)
        canvas.get_tk_widget().pack(fill='both',expand=True)
        canvas.draw()
        foot=ttk.Frame(popup,padding=6)
        foot.pack(fill='x')
        ttk.Label(foot,text='Both maps use the same color limits. Close this window to return to the gallery.').pack(side='left')
        ttk.Button(foot,text='Close',command=popup.destroy).pack(side='right')

    def restore_candidates(self):
        if not self.results or not self.hidden_candidates:return
        self.hidden_candidates.clear()
        self.clear_exclude_checks()
        self.tree.delete(*self.tree.get_children())
        for i,c in enumerate(self.results):
            self.tree.insert('', 'end', iid=str(i),values=(f"{c['dx']:+.1f}",f"{c['dy']:+.1f}",f"{c['ncc']:+.3f}",c['sigma'],f"{c['fraction']:.2f}",'+' if c['sign']==1 else '-'))
        for i,(_,_,_,_,tile) in enumerate(self.gallery_items):
            tile.grid(row=1+i//3,column=i%3,sticky='nsew',padx=3,pady=3)
        self.paint_gallery()
        self.status.set('Restored all candidates.')

    def show_tree_context_menu(self,event):
        iid=self.tree.identify_row(event.y)
        if not iid:return
        self.tree.selection_set(iid)
        self.tree.focus(iid)
        self.select()
        try:self.tree_menu.tk_popup(event.x_root,event.y_root)
        finally:self.tree_menu.grab_release()

    def move_candidate_selection(self, step):
        """Navigate visible candidates without losing keyboard focus."""
        ids=list(self.tree.get_children(''))
        if not ids:
            return 'break'
        selected=self.tree.selection()
        current=selected[0] if selected and selected[0] in ids else None
        if current is None:
            next_idx=0 if step>0 else len(ids)-1
        else:
            next_idx=max(0,min(len(ids)-1,ids.index(current)+step))
        iid=ids[next_idx]
        self.tree.selection_set(iid)
        self.tree.focus(iid)
        self.tree.see(iid)
        self.select()
        return 'break'

    def delete_tree_selected(self,event=None):
        selected=self.tree.selection()
        if selected:
            self.exclude_candidate(int(selected[0]))
        return 'break'  # Prevent the key from propagating to other widgets.

    def show_gallery_context_menu(self,event,index):
        # Matplotlib MouseEvent carries original Tk event for screen coordinates.
        gui_event=event.guiEvent
        if gui_event is None:return
        menu=tk.Menu(self,tearoff=0)
        menu.add_command(label='Delete candidate',command=lambda:self.exclude_candidate(index))
        try:menu.tk_popup(gui_event.x_root,gui_event.y_root)
        finally:menu.grab_release()

    def exclude_candidate(self,index):
        """Exclude one candidate from gallery/tree and future gallery exports.

        This does not delete measured data or alter the currently chosen manual shift.
        """
        if index in self.hidden_candidates or index>=len(self.results):return
        self.hidden_candidates.add(index)
        self.compare_selected.discard(index)
        self.exclude_selected.discard(index)
        if index in self.exclude_vars:self.exclude_vars[index].set(False)
        self._update_exclude_counter()
        if index in self.compare_vars:self.compare_vars[index].set(False)
        iid=str(index)
        visible_before=list(self.tree.get_children(''))
        was_selected=iid in self.tree.selection()
        deleted_position=visible_before.index(iid) if iid in visible_before else -1
        if self.tree.exists(iid):
            self.tree.delete(iid)
        if was_selected:
            remaining=list(self.tree.get_children(''))
            if remaining:
                next_iid=remaining[min(deleted_position,len(remaining)-1)]
                self.tree.selection_set(next_iid)
                self.tree.focus(next_iid)
                self.tree.see(next_iid)
                self.tree.focus_set()
                self.select()
        if index<len(self.gallery_items):
            self.gallery_items[index][4].grid_remove()
        # Repack visible cards to avoid holes in the gallery.
        self._regrid_visible_gallery()
        if self.tree.selection():
            self.highlight_gallery()
        self.status.set(f'Excluded candidate #{index+1}. {len(self.results)-len(self.hidden_candidates)} candidates remain. Restore excluded candidates to undo.')
        self.paint_gallery()

    def confirm_final(self):
        """Lock in the selected refined result and show XMCD only (no SUM)."""
        if self.stage not in ('refined','batch') or not self.tree.selection():
            messagebox.showinfo('Select refined candidate','Finish 0.1 px refinement and choose a candidate first.')
            return
        try:
            dx,dy=float(self.dx.get()),float(self.dy.get())
            if not np.isfinite(dx) or not np.isfinite(dy):
                raise ValueError('dx and dy must be finite.')
            self.final_dxdy=(dx,dy)
            self.reopened_final=None
            self.fft_data=None
            self.fft_vmax.set('')
            self.final_selected_idx=int(self.tree.selection()[0])
            self.final_confirmed=True
            # Initial limits follow mean +/-0.01, then user may edit each bound.
            _a,_b,_diff,_sum,_x,_y=self._final_cropped_arrays(dx,dy)
            _center=float(np.nanmean(_diff))
            if not getattr(self,'final_limits_user_set',False):
                self.final_lower.set(round(_center-0.01,8))
                self.final_upper.set(round(_center+0.01,8))
            self.update_final_preview()
            self.final_savebtn.configure(state='normal')
            self.tabs.select(self.final_tab)
            self.status.set('Final alignment confirmed. SUM is hidden in this final view. Adjust scale, preview, and save the XMCD image.')
        except Exception as exc:
            messagebox.showerror('Final confirmation failed',str(exc))

    def _final_canvas_resized(self,event):
        """Match the Matplotlib figure to the actual visible widget size.

        This prevents bottom tick labels from getting clipped by a fixed-size
        Figure when the window height changes or Windows uses display scaling.
        """
        if event.width<150 or event.height<130:
            return
        w,h=event.width/self.final_fig.dpi,event.height/self.final_fig.dpi
        old=self.final_fig.get_size_inches()
        if abs(old[0]-w)>.15 or abs(old[1]-h)>.15:
            self.final_fig.set_size_inches(w,h,forward=False)
            if self.final_confirmed:
                self.update_final_preview()

    @staticmethod
    def _pixel_edges(x,y):
        """Coordinates label pixel centers. Matplotlib extent must use outer pixel edges."""
        dx=float(np.median(np.diff(x))) if len(x)>1 else 1.0
        dy=float(np.median(np.diff(y))) if len(y)>1 else 1.0
        return [float(x[0]-dx/2),float(x[-1]+dx/2),
                float(y[0]-dy/2),float(y[-1]+dy/2)]

    @staticmethod
    def _crop_final_overlap(a,shifted,x,y):
        """Return a rectangular bounding box for the shared finite measured region.

        Cropping is only for final output.  Original A coordinates remain fixed,
        and blank samples *inside* the rectangle remain NaN/white.
        """
        valid=np.isfinite(a) & np.isfinite(shifted)
        rows=np.flatnonzero(valid.any(axis=1))
        cols=np.flatnonzero(valid.any(axis=0))
        if rows.size<2 or cols.size<2:
            raise ValueError('No common valid image area remains after shifting B.')
        ys=slice(int(rows[0]),int(rows[-1])+1)
        xs=slice(int(cols[0]),int(cols[-1])+1)
        a_crop=np.array(a[ys,xs],copy=True)
        b_crop=np.array(shifted[ys,xs],copy=True)
        common=valid[ys,xs]
        a_crop[~common]=np.nan
        b_crop[~common]=np.nan
        return a_crop,b_crop,np.asarray(x[xs]),np.asarray(y[ys])

    def _final_cropped_arrays(self,dx,dy):
        if self.reopened_final is not None:
            return self.reopened_final['arrays']
        a=self.a['z']; b=self.b['z']
        shifted=shift_image(b,dx,dy)
        validity=shift_image(self.b['good'].astype(float),dx,dy)
        shifted[(validity<.999)|(~self.a['good'])]=np.nan
        ac,bc,xc,yc=self._crop_final_overlap(a,shifted,self.a['x'],self.a['y'])
        diff=self.xmcd(ac,bc)
        summation=ac+bc
        return ac,bc,diff,summation,xc,yc

    def _plot_final(self,figure,diff,extent,low,high):
        """Draw the final map with one physical scale for X and Y.

        Position the axes in physical inches rather than stretching the data
        to fill a rectangular slot. The spines then coincide with the image
        outer pixel edges and the colorbar has exactly the same height.
        """
        figure.clear()
        fw,fh=map(float,figure.get_size_inches())
        has_bar=bool(self.final_show_colorbar.get())
        title=self.final_title.get().strip()
        caption=self.final_caption.get().strip()
        xlabel=self.final_xlabel.get().strip()
        ylabel=self.final_ylabel.get().strip()
        # Keep space for tick numerals even if axis labels are blank.
        left_in=0.88 if ylabel else 0.67
        right_in=1.15 if has_bar else 0.24
        bottom_in=1.05 if caption else (0.73 if xlabel else 0.53)
        top_in=0.58 if title else 0.22
        avail_w=max(0.15,fw-left_in-right_in)
        avail_h=max(0.15,fh-bottom_in-top_in)
        xrange=abs(float(extent[1])-float(extent[0]))
        yrange=abs(float(extent[3])-float(extent[2]))
        physical_ratio=xrange/yrange
        plot_w=min(avail_w,avail_h*physical_ratio)
        plot_h=plot_w/physical_ratio
        # Center the displayed image in the available axes rectangle.
        plot_x=left_in+(avail_w-plot_w)/2
        plot_y=bottom_in+(avail_h-plot_h)/2
        rect=[plot_x/fw,plot_y/fh,plot_w/fw,plot_h/fh]
        ax=figure.add_axes(rect)
        cmap=self.blue_white_red_cmap()
        norm=Normalize(vmin=low,vmax=high,clip=True)
        im=ax.imshow(diff,origin='lower',extent=extent,interpolation='nearest',
                     cmap=cmap,norm=norm,aspect='equal')
        ax.set_xlim(extent[0],extent[1])
        ax.set_ylim(extent[2],extent[3])
        ax.margins(0)
        ax.set_aspect('equal',adjustable='box',anchor='C')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title,fontsize=11,pad=7)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.7)
            spine.set_position(('outward',0))
        if has_bar:
            cbar_x=(plot_x+plot_w+0.20)/fw
            cax=figure.add_axes([cbar_x,plot_y/fh,0.16/fw,plot_h/fh])
            cb=figure.colorbar(im,cax=cax)
            cb.set_label(self.final_cbar_label.get().strip())
        if caption:
            figure.text(.5,0.025,caption,ha='center',va='bottom',fontsize=10)
        return ax

    def _save_image_only(self,path,diff,low,high):
        """Exact data-grid resolution, borderless, no axes or colorbar."""
        cmap=self.blue_white_red_cmap()
        norm=Normalize(vmin=low,vmax=high,clip=True)
        rgba=cmap(norm(np.ma.masked_invalid(diff)),bytes=True)
        # imshow(..., origin='lower') places y-max at the top of PNG.
        rgba=np.flipud(np.asarray(rgba,dtype=np.uint8))
        Image.fromarray(rgba,mode='RGBA').save(path)

    def update_final_preview(self):
        """Preview matches the chosen labels, scale and exported PNG."""
        if not self.final_confirmed or self.final_dxdy is None:return
        try:
            dx,dy=self.final_dxdy
            _a,_b,diff,_sum,x,y=self._final_cropped_arrays(dx,dy)
            low,high=self._get_final_limits(diff)
            valid=np.isfinite(diff)
            if not np.any(valid):raise ValueError('No valid overlapping pixels.')
            center=float(np.mean(diff[valid]))
            self.final_mean_display.set(f'Mean XMCD intensity: {center:.10g}  (valid pixels: {int(valid.sum()):,})')
            extent=self._pixel_edges(x,y)
            self._plot_final(self.final_fig,diff,extent,low,high)
            self.final_canvas.draw_idle()
            self.final_note.set(f'FINAL XMCD ONLY | dx={dx:+.1f} px, dy={dy:+.1f} px | cropped {len(x)} x {len(y)} px | mean={center:.6g} | scale=[{low:.6g}, {high:.6g}] | SUM hidden')
            self.final_limits_user_set=True
            self.status.set(f'Final preview: Blue={low:g}, Red={high:g}.')
        except Exception as exc:
            self.status.set(f'Final preview error: {exc}')
    @staticmethod
    def default_final_filename(path_a, path_b):
        """E.g. Image_215.txt + Image_216.txt -> [215_216].png."""
        def number(path):
            found=re.findall(r'\d+',Path(path).stem)
            return found[-1] if found else None
        a,b=number(path_a),number(path_b)
        if a is not None and b is not None:
            return f'[{a}_{b}].png'
        return f'[{Path(path_a).stem}_{Path(path_b).stem}].png'

    def open_saved_final(self):
        """Open an earlier final-export TXT and re-render without alignment.

        Only the six-column final export is accepted; raw image TXT files are
        intentionally rejected to avoid silently skipping alignment.
        """
        path=filedialog.askopenfilename(title='Open saved FINAL XMCD TXT',
                        filetypes=[('TXT final export','*.txt'),('All files','*.*')])
        if not path:return
        try:
            meta={}
            with open(path,encoding='utf-8-sig',errors='replace') as f:
                for line in f:
                    if not line.startswith('#'):break
                    body=line[1:].strip()
                    if ':' in body:
                        key,value=body.split(':',1)
                        meta[key.strip()]=value.strip()
            required=('dx_px','dy_px','subtraction_order','columns','file_A','file_B')
            if not all(key in meta for key in required):
                raise ValueError('Not a saved final XMCD TXT from this app (missing metadata).')
            if meta['columns'].split() != ['X','Y','A_ch2_per_ch0','aligned_B_ch2_per_ch0','SUM','XMCD']:
                raise ValueError('This TXT does not contain the six expected final image columns.')
            table=np.loadtxt(path,comments='#',ndmin=2)
            if table.ndim!=2 or table.shape[1]!=6 or table.shape[0]<4:
                raise ValueError('Invalid final TXT data: expected 6 columns.')
            if not np.isfinite(table[:,:2]).all():
                raise ValueError('Nonfinite image coordinates in final TXT.')
            x=np.unique(table[:,0]); y=np.unique(table[:,1])
            nx,ny=len(x),len(y)
            if nx*ny!=table.shape[0] or nx<2 or ny<2:
                raise ValueError('Final TXT does not contain a complete X/Y rectangle.')
            # This app writes X varying fastest, Y varying slowest.
            if not (np.allclose(table[:,0].reshape(ny,nx),x[None,:],rtol=0,atol=1e-7)
                    and np.allclose(table[:,1].reshape(ny,nx),y[:,None],rtol=0,atol=1e-7)):
                raise ValueError('Final TXT has unexpected XY ordering.')
            a,b,summation,diff=(table[:,i].reshape(ny,nx).copy() for i in (2,3,4,5))
            dx,dy=float(meta['dx_px']),float(meta['dy_px'])
            if meta['subtraction_order'] not in ('A - B','B - A'):
                raise ValueError('Unknown subtraction order in final TXT.')
            if not np.any(np.isfinite(diff)):
                raise ValueError('No finite XMCD pixels in final TXT.')
            # Set only after all checks, leaving previous work intact on error.
            self.reopened_final={'arrays':(a,b,diff,summation,x,y),
                                 'meta':meta,'path':path}
            self.final_dxdy=(dx,dy)
            self.final_confirmed=True
            self.final_selected_idx=None
            self.fft_data=None
            self.fft_vmax.set('')
            self.diff_order.set(meta['subtraction_order'])
            if 'color_lower_blue' in meta and 'color_upper_red' in meta:
                self.final_lower.set(float(meta['color_lower_blue']))
                self.final_upper.set(float(meta['color_upper_red']))
            self.final_limits_user_set=True
            self.final_savebtn.configure(state='normal')
            self.tabs.select(self.final_tab)
            self.update_final_preview()
            self.status.set(f'Opened saved final TXT: {Path(path).name}. Edit Blue/Red then save a new PNG/TXT; no realignment required.')
        except Exception as exc:
            messagebox.showerror('Open saved final failed',str(exc))

    def save_final(self):
        """Export a chosen refined alignment using the user's scientific PNG style.

        Operates on ORIGINAL ch2/ch0 images after subpixel interpolation, not on
        registration-filtered images. A stays fixed. B is shifted in pixel units.
        """
        if not self.final_confirmed or self.final_dxdy is None or (self.reopened_final is None and (self.a is None or self.b is None)):
            messagebox.showinfo('Confirm first', 'Confirm final alignment or open a previously saved final TXT first.')
            return
        if self.reopened_final is None and not self.tree.selection():
            messagebox.showinfo('Choose candidate', 'Select the final 0.1 px candidate first.')
            return
        try:
            dx,dy=self.final_dxdy
            if not (np.isfinite(dx) and np.isfinite(dy)):
                raise ValueError('Final shift must be finite.')
            a,shifted,diff,summation,x,y=self._final_cropped_arrays(dx,dy)
            low,high=self._get_final_limits(diff)
            valid=np.isfinite(diff)
            if valid.sum()<10:
                raise ValueError('Too few overlapping valid pixels for export.')
            center=float(np.mean(diff[valid]))
            order=self.diff_order.get()
            if self.reopened_final is None:
                initialname=self.default_final_filename(self.a['path'],self.b['path'])
            else:
                initialname=Path(self.reopened_final['path']).stem+'_contrast.png'
            output=filedialog.asksaveasfilename(
                title='Save final XMCD image (file prefix)',
                defaultextension='.png',
                initialfile=initialname,
                filetypes=[('PNG image','*.png')])
            if not output:return
            target=Path(output)
            if target.suffix.lower()!='.png':target=target.with_suffix('.png')
            stem=target.with_suffix('')
            extent=self._pixel_edges(x,y)
            # Draw a fresh frame using the cropped post-alignment X/Y coordinates.
            fig=Figure(figsize=(9,6),dpi=180)
            self._plot_final(fig,diff,extent,low,high)
            fig.savefig(target,dpi=180)
            image_only_path=None
            if self.final_save_image_only.get():
                image_only_path=str(stem)+'_image_only.png'
                self._save_image_only(image_only_path,diff,low,high)
            # Only PNG and TXT are exported. Metadata is embedded in the TXT
            # header to make any auxiliary CSV/NPZ unnecessary.
            xx,yy=np.meshgrid(x,y)
            columns=np.column_stack([
                xx.ravel(),yy.ravel(),a.ravel(),shifted.ravel(),
                summation.ravel(),diff.ravel()
            ])
            original_a=(self.reopened_final['meta']['file_A'] if self.reopened_final is not None else self.a['path'])
            original_b=(self.reopened_final['meta']['file_B'] if self.reopened_final is not None else self.b['path'])
            metadata=(
                f'XMCD final alignment\n'
                f'file_A: {original_a}\n'
                f'file_B: {original_b}\n'
                f'dx_px: {dx:.10g}\n'
                f'dy_px: {dy:.10g}\n'
                f'subtraction_order: {order}\n'
                f'color_map: Blue-White-Red (custom)\n'
                f'reopened_from: {self.reopened_final["path"] if self.reopened_final is not None else "original alignment"}\n'
                f'final_scale_mode: editable Blue / Red (AUTO button fills values)\n'
                f'color_center: {center:.10g}\n'
                f'color_lower_blue: {low:.10g}\n'
                f'color_upper_red: {high:.10g}\n'
                f'valid_pixels: {int(valid.sum())}\n'
                f'cropped_grid: {len(x)} x {len(y)}\n'
                f'crop_coordinate_bounds: x=[{x[0]:.10g},{x[-1]:.10g}] y=[{y[0]:.10g},{y[-1]:.10g}]\n'
                f'columns: X Y A_ch2_per_ch0 aligned_B_ch2_per_ch0 SUM XMCD'
            )
            txt_path=str(stem)+'.txt'
            np.savetxt(txt_path,columns,fmt='%.10g',delimiter='\t',header=metadata)
            saved=[str(target),txt_path]
            if image_only_path:saved.append(image_only_path)
            self.status.set(f'Final XMCD saved: {target} ({order}, dx={dx:+.1f}, dy={dy:+.1f}).')
            messagebox.showinfo('Final XMCD saved','Saved PNG / TXT only:\n'+'\n'.join(saved))
        except Exception as exc:
            messagebox.showerror('Final XMCD export failed',str(exc))

    def show_fft(self):
        """Display FFT of the final cropped XMCD, without repeating alignment."""
        if not self.final_confirmed or self.final_dxdy is None:
            messagebox.showinfo('Final XMCD needed',
                                'Confirm final alignment or OPEN SAVED FINAL TXT before computing FFT.')
            return
        try:
            dx,dy=self.final_dxdy
            _a,_b,diff,_sum,x,y=self._final_cropped_arrays(dx,dy)
            qx,qy,amplitude,log_amplitude=compute_xmcd_fft(diff,x,y,hann=self.fft_hann.get())
            self.fft_data=(qx,qy,amplitude,log_amplitude)
            self.auto_fft_contrast()
            self.tabs.select(self.fft_tab)
            self.status.set('FFT computed from final XMCD; original alignment and contrast settings unchanged.')
        except Exception as exc:
            messagebox.showerror('FFT failed',str(exc))

    def _fft_display_array(self):
        if self.fft_data is None:
            raise ValueError('Compute an FFT first.')
        _qx,_qy,amplitude,log_amplitude=self.fft_data
        mode=self.fft_display_mode.get()
        if mode=='Linear amplitude':
            return amplitude, '|FFT|'
        if mode=='Log amplitude':
            return log_amplitude, 'log10(1 + |FFT|)'
        if mode=='Log power':
            return np.log10(1.0 + np.square(amplitude)), 'log10(1 + |FFT|^2)'
        raise ValueError(f'Unsupported FFT display: {mode}')

    def auto_fft_contrast(self):
        if self.fft_data is None:
            return
        values,_label=self._fft_display_array()
        finite=values[np.isfinite(values)]
        vmax=max(float(np.percentile(finite,99.5)),1e-10)
        self.fft_vmax.set(f'{vmax:.8g}')
        self.update_fft_plot()

    def _fft_figure(self,figure):
        if self.fft_data is None:
            raise ValueError('Compute an FFT first.')
        qx,qy,_amplitude,_log_amplitude=self.fft_data
        display,label=self._fft_display_array()
        vmax=float(self.fft_vmax.get())
        if not np.isfinite(vmax) or vmax<=0:
            raise ValueError('FFT display max must be a positive finite number.')
        cmap=self.fft_colormap.get()
        if cmap not in ('gray','inferno','viridis','magma','plasma','cividis'):
            raise ValueError('Unknown FFT colormap.')
        extent=self._pixel_edges(qx,qy)
        figure.clear()
        ax=figure.add_subplot(111)
        im=ax.imshow(display,origin='lower',extent=extent,cmap=cmap,
                     vmin=0,vmax=vmax,interpolation='nearest',aspect='equal')
        # Hide both FFT coordinate axes in the PNG and preview.
        # qx and qy are still preserved in the FFT TXT export.
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(axis='both', which='both', bottom=False, top=False,
                       left=False, right=False, labelbottom=False,
                       labeltop=False, labelleft=False, labelright=False)
        ax.set_title(self.fft_title.get().strip())
        figure.colorbar(im,ax=ax,label=label,fraction=.045,pad=.04)
        figure.tight_layout()

    def update_fft_plot(self):
        if self.fft_data is None:
            return
        try:
            self._fft_figure(self.fft_fig)
            self.fft_canvas.draw_idle()
            qx,qy,_amp,_log_amp=self.fft_data
            _display,label=self._fft_display_array()
            self.fft_note.set(f'FFT size: {len(qx)} x {len(qy)} | '
                              f'Hann window: {"ON" if self.fft_hann.get() else "OFF"} | '
                              f'Display: {label}, {self.fft_colormap.get()} | '
                              'Frequency axes: cycles per original X/Y unit. '
                              'Compute/Refresh after changing Hann window.')
        except Exception as exc:
            messagebox.showerror('FFT contrast error',str(exc))

    def save_fft(self):
        """Save FFT display as PNG and raw amplitude/power and log values as TXT."""
        if self.fft_data is None:
            messagebox.showinfo('FFT not calculated','Click COMPUTE / REFRESH FFT first.')
            return
        try:
            vmax=float(self.fft_vmax.get())
            if not np.isfinite(vmax) or vmax<=0:
                raise ValueError('FFT display max must be positive and finite.')
            if self.reopened_final is not None:
                name=Path(self.reopened_final['path']).stem+'_FFT.png'
            else:
                name=Path(self.default_final_filename(self.a['path'],self.b['path'])).stem+'_FFT.png'
            output=filedialog.asksaveasfilename(
                title='Save 2D FFT PNG and TXT',defaultextension='.png',
                initialfile=name,filetypes=[('PNG image','*.png')])
            if not output:return
            target=Path(output)
            if target.suffix.lower()!='.png':target=target.with_suffix('.png')
            self._fft_figure(self.fft_fig)
            self.fft_fig.savefig(target,dpi=180)
            qx,qy,amplitude,log_amplitude=self.fft_data
            power=np.square(amplitude)
            log_power=np.log10(1.0+power)
            xx,yy=np.meshgrid(qx,qy)
            table=np.column_stack([xx.ravel(),yy.ravel(),amplitude.ravel(),
                                   log_amplitude.ravel(),power.ravel(),log_power.ravel()])
            txt=target.with_suffix('.txt')
            np.savetxt(txt,table,fmt='%.10g',delimiter='\t',
                       header=('2D FFT of final cropped XMCD\n'
                               'Mean of finite pixels subtracted; invalid pixels zero-filled after mean removal\n'
                               f'Hann_window: {bool(self.fft_hann.get())}\n'
                               'Frequency: cycles per original X/Y coordinate unit\n'
                               f'Image_title: {self.fft_title.get().strip()}\n'
                               f'Display: {self.fft_display_mode.get()}\n'
                               f'Colormap: {self.fft_colormap.get()}\n'
                               f'Display_max: {vmax:.10g}\n'
                               'columns: qx qy abs_FFT log10_1_plus_abs_FFT abs_FFT_squared log10_1_plus_abs_FFT_squared'))
            messagebox.showinfo('FFT saved',f'Saved:\n{target}\n{txt}')
            self.status.set(f'Saved 2D FFT: {target.name} and {txt.name}')
        except Exception as exc:
            messagebox.showerror('FFT save failed',str(exc))

    def export(self):
        if self.a is None:
            messagebox.showinfo('Load first','Load two files before exporting');return
        try:
            dx,dy=float(self.dx.get()),float(self.dy.get())
            a,b,shifted=self.arrays()
            folder=filedialog.askdirectory(title='Choose output folder')
            if not folder:return
            prefix=f'{Path(self.a["path"]).stem}_vs_{Path(self.b["path"]).stem}'
            base=Path(folder)/prefix
            xx,yy=np.meshgrid(self.a['x'],self.a['y'])
            # Explicitly preserve physical XY coordinates and NaNs at uncovered edges.
            difference=self.xmcd(a,shifted)
            rows=np.column_stack([xx.ravel(),yy.ravel(),a.ravel(),shifted.ravel(),difference.ravel()])
            txt=str(base)+'_aligned.txt'
            np.savetxt(txt,rows,fmt='%.10g',header='X Y reference_ratio moving_shifted_ratio xmcd_'+('A_minus_B' if self.diff_order.get()=='A - B' else 'B_minus_A'),comments='')
            png=str(base)+'_comparison.png'
            self.fig.savefig(png,dpi=160)
            if self.gallery_data and len(self.hidden_candidates)<len(self.gallery_data):
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                active=[i for i in range(len(self.gallery_data)) if i not in self.hidden_candidates]
                fig=Figure(figsize=(12,3.3*((len(active)+2)//3)),dpi=120,layout='constrained')
                axs=fig.subplots((len(active)+2)//3,3,squeeze=False)
                lo,hi=self.limits();cm=self.cmap()
                for i,ax in enumerate(axs.flat):
                    if i>=len(active):ax.axis('off');continue
                    idx=active[i]
                    c=self.results[idx]
                    ax.imshow((-self.gallery_data[idx] if self.diff_order.get()=='A - B' else self.gallery_data[idx]),origin='lower',cmap=cm,norm=Normalize(vmin=lo,vmax=hi,clip=True))
                    ax.set_title(f'#{idx+1} dx={c["dx"]:+.1f} dy={c["dy"]:+.1f} NCC={c["ncc"]:+.3f}',fontsize=9)
                    ax.set_xticks([]);ax.set_yticks([])
                FigureCanvasAgg(fig)
                fig.savefig(str(base)+'_gallery.png',dpi=140)
            self.status.set(f'Exported: {txt}, {png}')
            messagebox.showinfo('Export complete',f'Saved PNG/TXT:\n{txt}\n{png}\n\nNaN means outside valid overlapping measurement.')
        except Exception as e:messagebox.showerror('Export failed',str(e))


if __name__=='__main__':
    App().mainloop()
