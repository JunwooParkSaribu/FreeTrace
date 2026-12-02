"""Memory checks for the localization.

FreeTrace reads the whole video into the RAM, then works on a few frames at a time (a batch). The sliding windows of
a batch are the largest thing it builds: (frames of the batch) x (pixels of a frame) x (pixels of a window) numbers.
The functions below say how much memory is free on this machine, how much a video and one frame of a batch need,
and how many frames can be worked on at once, so that FreeTrace asks for no more memory than there is and stops
with a clear message when the machine is too small.

All sizes are in bytes. A function returns None when the size cannot be known (the callers then keep the usual
batch size and do not stop the run).
"""
import os
import sys

SAFETY = 0.7                  # share of the free memory that FreeTrace lets itself use
READ_SAFETY = 0.9             # ... and for reading the video, whose size is known exactly
# What one frame of a batch costs, in units of its sliding windows (pixels x window area x 4 bytes). Measured with
# frames of 256 to 1024 px and windows of 7 to 19 px (FreeTrace_comparison/update4_robust/measure_py2.py):
WINDOW_COPIES_CPU = 2.1       # CPU path, RAM: 1.91 to 2.00 (the windows and their centred copy)
WINDOW_COPIES_GPU_RAM = 2.5   # graphics-card path, RAM: 2.32 to 2.45 (the windows are cut in the RAM for batches below 50 frames)
WINDOW_COPIES_GPU = 2.3       # graphics-card path, memory of the card: 2.02 to 2.21
FRAME_BYTES_PER_PIXEL = 100   # the other arrays of one frame of a batch (padded frame, maps, noise measure), per pixel
DENSITY_BYTES_PER_PIXEL = 8.5  # the density image, per pixel of it: its values and the copy sorted for the quantile (measured 6.8 to 7.6)
LOC_VIDEO_BYTES_PER_PIXEL = 6.5  # the video of the localizations, per pixel of the video: two 8-bit colour copies (measured 6.0)
MB = 1024.0 * 1024.0
GB = 1024.0 * MB


def _from_environment(name):
    """A size given in megabytes in the environment (used to try FreeTrace with less memory than the machine has)."""
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        return max(0.0, float(value)) * MB
    except ValueError:
        return None


def available_ram():
    """RAM that a program can still take, in bytes; None when it cannot be read."""
    forced = _from_environment('FREETRACE_AVAILABLE_RAM_MB')
    if forced is not None:
        return forced
    try:
        import psutil
        return float(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        if sys.platform.startswith('linux'):
            with open('/proc/meminfo') as fh:
                for line in fh:
                    if line.startswith('MemAvailable:'):
                        return float(line.split()[1]) * 1024.0
        elif sys.platform == 'win32':
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                            ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                            ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                            ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                            ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
            status = _Status()
            status.dwLength = ctypes.sizeof(_Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return float(status.ullAvailPhys)
        elif sys.platform == 'darwin':
            import subprocess
            out = subprocess.run(['vm_stat'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5).stdout
            page = 4096.0
            pages = 0.0
            for line in out.splitlines():
                if 'page size of' in line:
                    page = float(line.split('page size of')[1].split()[0])
                for key in ('Pages free', 'Pages inactive', 'Pages speculative'):
                    if line.startswith(key):
                        pages += float(line.split(':')[1].strip().rstrip('.'))
            if pages > 0:
                return pages * page
    except Exception:
        pass
    return None


def available_gpu_memory():
    """Free memory of the graphics card (cupy), in bytes; None when it cannot be read."""
    forced = _from_environment('FREETRACE_AVAILABLE_VRAM_MB')
    if forced is not None:
        return forced
    try:
        import cupy as cp
        free_mem, _total = cp.cuda.Device(0).mem_info
        return float(free_mem)
    except Exception:
        return None


def video_shape(filepath):
    """(frames, height, width, bytes per pixel in the file) of a .tif or .nd2 video, read from its header only;
    None when it cannot be read that way."""
    try:
        name = filepath.split('/')[-1]
        if '.nd2' in name:
            import nd2
            with nd2.ND2File(filepath) as fh:
                shape, itemsize = tuple(fh.shape), fh.dtype.itemsize
        elif '.tif' in name:
            import tifffile
            with tifffile.TiffFile(filepath) as tif:
                series = tif.series[0]
                shape, itemsize = tuple(series.shape), series.dtype.itemsize
        else:
            return None
        if len(shape) == 2:
            return 1, int(shape[0]), int(shape[1]), int(itemsize)
        if len(shape) == 3:
            return int(shape[0]), int(shape[1]), int(shape[2]), int(itemsize)
    except Exception:
        pass
    return None


def read_need(frames, height, width, itemsize):
    """RAM needed to read and normalise a video: the file's own numbers and the normalised copy (4 bytes per pixel),
    which exist together, and one frame in double precision."""
    pixels = float(frames) * height * width
    return pixels * (itemsize + 4.0) + 8.0 * height * width


def frame_need(height, width, window_size, shift=1, gpu=False):
    """(RAM, graphics-card memory) that one more frame in a batch needs."""
    crops = float(len(range(0, height, shift))) * len(range(0, width, shift))
    windows = crops * window_size * window_size * 4.0
    other = float(height) * width * FRAME_BYTES_PER_PIXEL
    if gpu:
        return windows * WINDOW_COPIES_GPU_RAM + other, windows * WINDOW_COPIES_GPU
    return windows * WINDOW_COPIES_CPU + other, 0.0


def frames_that_fit(height, width, window_size, shift=1, gpu=False):
    """How many frames can be worked on at once with the memory that is free now (0 = not even one); None when the
    free memory cannot be read. Also returns the sizes it used, for the messages: (frames, need of one frame in RAM,
    free RAM, need of one frame on the card, free memory of the card)."""
    ram_need, card_need = frame_need(height, width, window_size, shift, gpu)
    ram = available_ram()
    card = available_gpu_memory() if gpu else None
    fit = None
    if ram is not None:
        fit = int(SAFETY * ram // ram_need)
    if gpu and card is not None:
        on_card = int(SAFETY * card // card_need)
        fit = on_card if fit is None else min(fit, on_card)
    return fit, ram_need, ram, card_need, card


def density_image_need(image_pixels):
    """RAM needed to draw the density image of image_pixels pixels."""
    return float(image_pixels) * DENSITY_BYTES_PER_PIXEL


def gb(size, decimals=1):
    """A size in bytes as text, in GB (in MB below 1 GB)."""
    if size is None:
        return 'unknown'
    if size >= 0.95 * GB:
        return f'{size / GB:.{decimals}f} GB'
    return f'{size / MB:.{decimals - 1}f} MB'


def two_sizes(first, second):
    """Two sizes that are compared in one sentence, as texts. They must not show the same number: more digits are
    given when they would. A size that is None reads 'unknown'."""
    decimals = 1
    if first is not None and second is not None:
        while decimals < 4 and gb(first, decimals) == gb(second, decimals):
            decimals += 1
    return gb(first, decimals), gb(second, decimals)


def need_and_free(need, free):
    """'X of free memory, and Y are free'. free may be None (not readable): only the need is given then."""
    if free is None:
        return f'{gb(need)} of free memory'
    need_text, free_text = two_sizes(need, free)
    return f'{need_text} of free memory, and {free_text} are free'


def loc_video_need(video_pixels):
    """RAM needed to make the video of the localizations of a video of video_pixels pixels (all frames together)."""
    return float(video_pixels) * LOC_VIDEO_BYTES_PER_PIXEL


def cannot_read(video, free, purpose=''):
    """The message for a video that does not fit in the RAM. video: what video_shape() returned (or None); free: the
    free RAM (or None); purpose: '' or for example ' for the preview'."""
    text = f'Not enough memory (RAM) to read this video{purpose}'
    if video is not None:
        text += f': {video[0]} frames of {video[1]} x {video[2]} pixels need about {need_and_free(read_need(*video) / READ_SAFETY, free)}'
    return text + '. Close other programs, or use a shorter or cropped video.'


def video_fits(video, free):
    """False when the video is known not to fit in the free RAM."""
    return video is None or free is None or read_need(*video) <= READ_SAFETY * free


def cannot_localize(height, width, window_size, ram_need, ram_free, what='localize this video'):
    """The message for a frame that does not fit in the RAM, even alone."""
    text = (f'Not enough memory (RAM) to {what}: one frame of {height} x {width} pixels with a {window_size} x {window_size} '
            f'window needs about {need_and_free(ram_need / SAFETY, ram_free)}')
    return text + '. Use a smaller PSF width, crop the video, or close other programs.'


def ran_out(height, width, window_size, what='localize this video'):
    """The message when the memory runs out during the work although the estimate said it would hold."""
    return (f'Not enough memory (RAM) to {what}: the memory ran out while one frame of {height} x {width} pixels with a '
            f'{window_size} x {window_size} window was worked on. Use a smaller PSF width, crop the video, or close other programs.')


def warn(text):
    """A message for the user, on the error stream (the one the GUI shows in its log); on the standard output when
    there is no error stream."""
    try:
        if sys.stderr is not None:
            print(text, file=sys.stderr, flush=True)
            return
    except Exception:
        pass
    print(text, flush=True)
