# TagLab — Perry Institute fork: changes for upstream review

One hundred and twenty-eight commits made while annotating coral reef photomosaics at the Perry Institute for
Marine Science. Most are fixes and limit removals that are not specific to our workflow; some are
new tools; a few are ours alone. This document sorts them so you can tell which is which.

It covers version **2026.12.16.1**: every commit of ours up to 16 December 2026. Every
commit is listed below by its hash, except those that only edit this document or the version number. The
work up to 18 August 2026 comes first in the table below, what was done since 5 November after it; the
sections are by subject.

| | |
|---|---|
| **Forked at** | `0150d84`, 20 May 2026 — "first working version of the georeferencing tool" |
| **Merged with** | `aea51ca`, upstream 2026.11.4 (4 November 2026) — nothing of upstream `main` is missing |
| **Commits** | 128 besides merges, those for this document and for version numbers included |
| **Diff** | +19795 / −1235 across 104 files against `aea51ca`, this document aside |
| **New dependencies** | none — `install.py` fetches one more file, no new packages; `dependencies.md` untouched |
| **New model files** | one, needed only by Identify Corals; not in the repository, `install.py` and `update.py` download it |
| **Repo** | `https://github.com/wogreene/TagLab`, branch `main` |

Each entry is labelled:

- **ADOPT** — a defect fix or limit removal with no change in intended behaviour. Should apply cleanly.
- **DISCUSS** — sound, but changes numbers, semantics, or a default. Needs your call.
- **FORK ONLY** — specific to how we distribute this build. Listed for completeness; do not merge.

---

## At a glance

| Change | Status | Commit |
|---|---|---|
| Surface area returned planar area | DISCUSS | `73bb9f5` |
| Stock surface area kept as a setting | DISCUSS | `702075d` |
| DEM at its own resolution | ADOPT | `73bb9f5` |
| Overhang clipping in surface area | DISCUSS | `73bb9f5` |
| 32767 px load limit removed | ADOPT | `fed07dc` |
| Map memory 12.6 → 4.4 bytes/px | ADOPT | `fed07dc` |
| 1-, 2- and 4-band images no longer crash | ADOPT | `fed07dc` |
| GDAL cache cap and memory-mapped decode | ADOPT | `8fa1ba2` |
| Offer a reduced-resolution copy | DISCUSS | `7fcea17` |
| Dataset export at any map size | DISCUSS | `7500ef7` |
| Clicks tool work area sized to hardware | ADOPT | `a40c4b9` |
| CPU-path limits for machines without CUDA | ADOPT | `1174ab6` |
| Whole-map point sampling excluding nodata | ADOPT | `99af0da` |
| Data table: regions across the border of the working area | DISCUSS | `9aafaf1` |
| Randomly placed, randomly angled working area | DISCUSS | `0cd7cd0`, `10a8047` |
| Merging separated regions produced a broken one | ADOPT | `d49bd16` |
| Grouping pieces of one colony | DISCUSS | `d9e15c4`, `cb54218` |
| Data panel formatted by position, not by name | ADOPT | `5fd62a2` |
| Labels panel column widths | ADOPT | `3b0f277` |
| Labels panel icons undersized and left-aligned | ADOPT | `2fcd8b0` |
| Co-registration ran out of memory on a large map | ADOPT | `131cde8` |
| Co-registered map clipped to the original canvas | ADOPT | `9591444` |
| A coarser DEM moved by the wrong amount | ADOPT | `48071fe` |
| Aligned copies written uncompressed | ADOPT | `27ea9cb` |
| Alignment preview black on a large map | ADOPT | `5ed5d6e` |
| Displaying a DEM cost 52 bytes a pixel | ADOPT | `2f2a759` |
| DEM nodata painted instead of left clear | ADOPT | `3d64843` |
| Keyboard labelling from the data table | ADOPT | `5f2f776` |
| Save prompt only when something changed | ADOPT | `c74d13f` |
| Ask before discarding unsaved work | ADOPT | `ae4379d` |
| DEM drawn as coloured shaded relief | DISCUSS | `a09704b` |
| Console warnings cleared | ADOPT | `79f6ce2`, `b9d3a76` |
| Manual corrected on export size | ADOPT | `e7c3703` |
| **Since 5 November** | | |
| TagLab would not start without `ultralytics` | ADOPT | `6ae94b4` (merge) |
| Georeferenced label map with a working area threw | ADOPT | `6ae94b4` (merge) |
| Shapefile export called a renamed function | ADOPT | `4188869` |
| Coraline did not configure with CMake 4 | ADOPT | `c47e6c2` |
| Exports with attributes failed with NumPy 2 | ADOPT | `bf0454d` |
| Reef Archive export failed without a working area | ADOPT | `10a8047` |
| Autosave ended the program, and was never read back | ADOPT | `9300fbc` |
| Keyboard shortcuts crashed without a map | ADOPT | `7cb0c90` |
| Grid cells at the edges could not be marked | ADOPT | `807ee09` |
| Second viewer stuck on Pan in split screen | ADOPT | `87e8477` |
| Grid reappeared with its checkbox off | ADOPT | `6efa534` |
| Maps of a closed project stayed in memory | ADOPT | `e5edfc3` |
| Opening a project failed now and then | ADOPT | `79e9a4f` |
| Moved map files found by themselves, the others asked for by name | ADOPT | `bf7a03b` |
| Changing many classes froze the window | ADOPT | `9c9762c` |
| Labelling could not be undone | ADOPT | `d8c8249` |
| Unmatching called the new regions dead | ADOPT | `dcabf79` |
| AI tools on the GPU of Apple Silicon Macs | ADOPT | `69fe4d8` |
| Surface area lost when the project closed | ADOPT | `e81bd16` |
| Window and tools fit a laptop screen | ADOPT | `3fd8922`, `48b5ae3` |
| Panel margins, scrollbars and tooltips | DISCUSS | `acbda7c`, `33fd44b`, `c04fb48` |
| Negative clicks on a Mac trackpad | ADOPT | `10b47c7`, `48b5ae3` |
| Delete key of a Mac | ADOPT | `c967959` |
| Help window | ADOPT | `07b8dc4`, `744e8f4` |
| How-to of a tool folds once it is used | DISCUSS | `8f265bb` |
| Point marks and id labels follow the zoom | DISCUSS | `ddadf33` to `bebbbde` |
| Clicks tool can break a region into several | DISCUSS | `cfe093e` |
| Small new regions flagged | DISCUSS | `3c0f5c3`, `f81983f` |
| Regions copied from another timepoint | DISCUSS | `4f29345` |
| Isolate Clicker | DISCUSS | `4c2944b`, `9f6c6d4`, `a47b46f`, `68e2256` |
| Seed from Timepoint | DISCUSS | `461747e` |
| Reviews that resume, with any tool | DISCUSS | `8e00a1c`, `a9c6462`, `d2e9a8f`, `1b71cac`, `4884a59` |
| Breaking the links that share a class | DISCUSS | `ee644cd` |
| Identify Corals | DISCUSS | `65e4fb3` |
| Median depth and height of colonies | DISCUSS | `e7d4be2` |
| Point-count mode, with codes of its own | DISCUSS | `743b7af` |
| Classes, and links, from another timepoint | DISCUSS | `ef10d40` |
| Automatic matching by nearness, flagged and reviewed | DISCUSS | `f8b7361` |
| Guided sweep, and what has been looked at | DISCUSS | `14b5cc5`, `23483bd`, `43c574e`, `f319ae6` |
| Colors adjusted as a map is shown | DISCUSS | `86339fe` |
| Statistics report as a PDF | DISCUSS | `cb70294`, `1a86d54`, `24c1d35` |
| Four-letter coral codes in the labels panel | DISCUSS | `7ac985c` |
| Caribbean dictionary | FORK ONLY | `a963053` |
| **Distribution** | | |
| Forced-update lockout disabled, then removed | FORK ONLY | `fed07dc`, `d653710` |
| New versions offered in a dialog, and installed from it | FORK ONLY | `d653710` |
| `update.py` rewritten | FORK ONLY | `a1a567e`, `dca9556` |
| Identify Corals network downloaded on install and update | FORK ONLY | `e3ea76d` |
| Time benchmark in the README | FORK ONLY | `c3c7bec` |

---

## Found while merging upstream 2026.11.4

These concern upstream `main` as it is at `aea51ca`, and are small.

### TagLab does not start unless `ultralytics` is installed — ADOPT (`6ae94b4`)

**Upstream:** `TagLab.py` imports `models.trainYolo11` at the top, which imports `ultralytics`. That is
in neither `install.py` nor `dependencies.md`, so a machine that has never trained a YOLO model cannot
open TagLab at all.

It is imported where it is used, and training says what is missing.

### A georeferenced label map with a working area throws — ADOPT (`6ae94b4`)

**Upstream:** `createPolygonFromWorkingArea` was changed to take a filename (`2304ae0`), while
`saveGeorefLabelMap` still passes it a transform, which `rio.open` rejects. The caller now passes the
filename it already has. Exercised both ways: 600×600 without a working area, cropped to 300×260 with
one.

### The shapefile export calls a function that was renamed — ADOPT (`4188869`)

**Upstream:** Export Regions As Shapefile calls `rasterops.write_shapefile`, now
`write_annotations_as_shapefile`, and raises an `AttributeError`.

### Exports with attributes fail with NumPy 2 — ADOPT (`bf0454d`)

**Upstream:** `np.NaN`, gone from NumPy 2.0, is used for attributes a region has no value for, in the
shapefile and the data table exports.

### The Reef Archive and point exports fail without a working area — ADOPT (`10a8047`)

**Upstream:** `exportDataForReefArchive` takes the corners of a working area there may not be, and passes
the `Annotation` where its regions are needed. The working area is also written as EPSG:4326 whatever
the map is in. `exportAnnPointsForCoralNet` has the first of these too. Parts of a larger commit.

### Coraline does not configure with CMake 4 — ADOPT (`c47e6c2`)

**Upstream:** `cmake_minimum_required(VERSION 3.1)`. CMake 4 dropped compatibility below 3.5, so
`install.py` aborts. Raised to 3.10.

Where the merge conflicted, our side was kept: the update lockout, and two hunks of the rewritten
dataset export. Your YOLO format is taken up there.

---

## Measurement

### Surface area has been reporting the planar area — DISCUSS (`73bb9f5`)

**Upstream:** `gdal.DEMProcessing` derives a slope raster, and the filter `slope[slope > 87] = 0`
discards near-vertical cells.

On a DEM in a geographic CRS the horizontal unit is degrees while elevations are metres, so with the
GDAL we had then the derived slope was about 89.999° almost everywhere. (GDAL 3.13 converts degrees
itself, so upstream's code gives the slope-based area there now.) The filter then zeroes essentially every pixel,
and `cos(0) = 1`. On a real 9317×9737 reef DEM the mean correction factor came out at exactly
1.000000 — every region reported its planar area.

The slope calculation is replaced by the triangulated area of each DEM cell computed from its four
corner heights. That is the exact area of the interpolated surface, needs no trigonometry, and
stays correct on near-vertical faces. GDAL is no longer involved, and the 363 MB `slope.tif`
written to disk on every calculation is gone.

Validated against known geometry:

| | |
|---|---|
| Ramps at 30°, 45°, 60° | exact |
| Hemispherical cap of known area | −0.7% |

> **This changes published numbers.** Any project whose surface areas were exported before this fix
> holds planar values. After it, the same regions report larger areas. That is a correction, but it
> is not backwards compatible — hence the setting below.

### Stock surface area kept as a setting — DISCUSS (`702075d`)

For those whose earlier numbers have to stay comparable, Settings > General > Surface area can be set to
**Slope (stock TagLab)**: upstream's calculation, slopes over 87° counted as flat and no outlier clipping.
Its quirk is kept too: GDAL gives the pixels on the edge of the DEM and those next to nodata a slope of
−9999, which counts as a factor of about 6.4, so a region on a hole in the DEM gets a large number
rather than none. On a projected DEM on the grid of the map it gives upstream's numbers, checked against
upstream's own function on the same DEM and regions (equal to 1 part in 10⁷).

The rest of this version's handling is kept with it: a DEM in degrees or without georeferencing is
processed with its pixel size in metres, taken from the map's, and a DEM at its own resolution works, each
pixel of a region taking the factor of the DEM pixel it is in. Depth and height are the same either way.
The default is the triangulated surface.

### A DEM can keep its own resolution — ADOPT (`73bb9f5`)

**Upstream:** the DEM is assumed to share the orthomosaic's pixel grid.

A 2 mm DEM against a 0.5 mm ortho is a far lighter product than resampling to full resolution, and
where both are georeferenced their geotransforms state exactly how they line up. Composing the two
transforms handles any ratio — verified exact from 1× to 8.759×.

The DEM's pixel size in mm is derived from the ortho's pixel size times that ratio, which is
dimensionless, so projected, geographic and wholly unreferenced rasters all work with no
CRS-specific code. (This matters for collaborators working from unreferenced JPEG imagery in local
coordinates.) Regions are still sampled at ortho resolution and only the area ratio comes from the
DEM, so an outline keeps its full precision instead of being quantised to the DEM cell. A region
not fully covered by valid DEM is left blank rather than given a number derived from a hole.

### Clipping the overhang artefact — DISCUSS (`73bb9f5`)

An outline sometimes catches the lip of an overhang or the edge of a shelf beside the colony. Those
cells are a step between two surfaces, and a few of them can double a region's reported area. They
are separable from genuine steepness by their distribution: they concentrate on the thin line of
the step. Each region's per-pixel factors are clipped at its own 95th percentile.

| Cap with a substrate crevice cut into it | |
|---|---|
| Three crevice cases, before | +67% / +92% / +28% |
| Three crevice cases, after | under 1% |
| Cost to a clean dome | −0.7% |

Regions losing more than a quarter are listed afterwards so the outline can be checked. Erosion was
tried first and made the worst cases worse, since crevices run through regions rather than hugging
their edges.

> **A heuristic with a hard-coded constant.** `SURFACE_OUTLIER_PERCENTILE = 95.0` is a judgement
> call, not a derived value. It is deliberately one-sided in effect: because the factors are built
> from squared gradients, both an overhang above a colony and a dropoff below it produce large
> factors, so clipping the top tail catches both. It is not exposed in the UI. If you adopt this, it
> probably wants to be a setting.

### Median depth and height of colonies — DISCUSS (`e7d4be2`)

Calculate Surface Area also gives each region fully on the DEM its median depth, the median
elevation with the sign changed, in m, and its height, its highest elevation less its lowest, in cm.
Both are in the data table and shapefile exports and the information panel.

The height leaves out the top and bottom 1% of the region's pixels (`HEIGHT_TRIM_PERCENTILE`). The
plain highest and lowest are set by the few pixels of an outline that reach over a ledge: on one reef,
33 of 45 colonies over 200 cm² came out taller than wide, against 2 with the trim, and a colony
19 cm across went from 103 cm to 9.8 cm. On a slope the height includes the drop across the colony.

> **A DEM has one height per point.** Small colonies on near-vertical faces still come out too tall,
> up to a metre for a few cm², their surface area being 30 times their planar area. The depth is
> relative to the datum of the DEM.

### Surface area was lost when the project closed — ADOPT (`e81bd16`)

**Upstream:** `Blob.toDict` does not write the surface area, so it has to be calculated again in each
session before an export, and `copy()` carries it into an edited region, whose outline it no longer
fits.

It is saved with the depth and the height, for the regions measured only, and older projects read
as unmeasured. Editing an outline, or copying it to another timepoint, clears all three.

---

## Large maps and memory

Our working orthomosaics run to roughly 60000×60000 px.

### The 32767×32767 limit applies to drawing, not loading — ADOPT (`fed07dc`)

**Upstream:** maps larger than 32767 px on a side are refused at load.

On Qt 5.15 that clamp applies only when *drawing into* an image. Allocating, cropping and displaying
larger maps all work, as does rendering annotations at those coordinates. The practical limit is now
memory. Where the paint clamp genuinely does apply, the code fails loudly instead of emitting black
pixels: `genutils.QT_RASTER_COORD_LIMIT` guards those call sites and surfaces the reason in a
dialog.

Also in this commit: an undecodable map is reported as such, rather than reopening the "couldn't
find the map" file dialog whose filter did not even list `.tif`.

### A loaded map costs 4.4 bytes per pixel, not 12.6 — ADOPT (`fed07dc`)

`Channel.loadRGB` decodes in 1024-row stripes directly into the BGRA buffer QImage expects, rather
than reading the whole `(c,h,w)` array, transposing it, building a second array and copying again.
`QGraphicsBigImageItem` paints straight from the QImage, replacing the `QGraphicsPixmapItem` that
held a second full-resolution copy, and the overlay is its own item instead of being composited into
a copy of the entire map.

The same commit fixes an `UnboundLocalError` on 1-, 2- and 4-band images, and resolves the filename
against the TagLab directory as the DEM channel already did.

| 40000×40000 JPEG/YCbCr GeoTIFF | |
|---|---|
| Load time | ~7 s |
| Resident | 6.6 GB |
| Pixels either side of the old 32767 boundary | correct |

### GDAL cache cap and memory-mapped decode — ADOPT (`8fa1ba2`)

GDAL's block cache defaults to 5% of physical RAM — 3.2 GB on a 64 GB machine — but decoding a map
is one sequential pass in which every block is read exactly once, so a large cache buys nothing and
is charged against the same budget as the image. It is capped at 256 MB, set before `rasterio` is
imported because GDAL reads `GDAL_CACHEMAX` at library init rather than lazily. An explicit value in
the environment still wins.

Images above 512 MB of pixels decode into a memory-mapped scratch file. Anonymous memory must be
covered by RAM or the pagefile; a file-backed mapping need not, so the pages become evictable and
the machine only holds the part of the map being looked at. The scratch file removes itself when its
last handle closes — `O_TEMPORARY` on Windows, unlink-while-open elsewhere — so a crash cannot leave
gigabytes behind, and anything that goes wrong falls back to ordinary memory.

| Abaco orthomosaic, 37268×38950 | Before | After |
|---|---|---|
| Peak | 11.57 GB | 6.53 GB |
| Private commit | 5.41 GB | 0.05 GB |
| Load time | 16 s | 9.8 s |

### Offer a reduced-resolution copy when a map will not fit — DISCUSS (`7fcea17`)

Adding a map estimates what it will cost to hold, at 4 bytes per pixel, against free physical
memory. Where it will not comfortably fit, TagLab offers to work from a copy reduced by a power of
two instead of loading it anyway and thrashing.

The reduction is written as a new raster rather than applied to pixels after loading. That matters:
the copy carries a geotransform matching its own pixels, so shapefile, DXF and SVG export,
georeferenced label maps, DEM alignment and surface area all keep working against it untouched.
Downscaling only the in-memory pixels would have left the seven places in `RasterOps` that convert
pixel to world coordinates silently wrong by the reduction factor. A photogrammetry ortho normally
carries overview pyramids, so GDAL reads the reduction out of one rather than touching
full-resolution data — reducing the Abaco map by 4 took 3 seconds.

Nothing changes on a machine with room to spare: the check returns the original file and no dialog
appears. This is a new user-facing prompt, which is why it is flagged rather than assumed.

---

## Dataset export

### Rasterise class codes directly instead of painting colours and reading them back — DISCUSS (`7500ef7`)

**Upstream:** export builds a full-size RGB image, paints every region in its class colour, converts
to a numpy array, then matches colours to recover an int64 code per pixel. It also refuses to run at
or near full resolution on a large map — the "image to export is too big" message — because
`QImage.scaled()` returns black past 32767.

Regions are now filled straight into a uint8 code array with `cv2.fillPoly`, and each tile is cut
and rescaled from the orthoimage on its own rather than rescaling the whole map. Region ids are no
longer packed into RGB channels and unpacked again in every tile.

| 20000×20000 map | |
|---|---|
| `createLabelImage` | 5.59 GB → 0.37 GB (15× less) |
| Peak working set | 0.54 GB |
| Per-tile rescale vs whole-map | bit-identical at 0.5, 0.667, 1.0 |

> **Region outlines shift by about a pixel.** The new raster agrees with `blob.getMask()`, which is
> how `blob.area` is already measured. On a 120 px radius region the old raster was 608 pixels short
> of the mask; the new one matches exactly. This is the more correct behaviour, but exports will
> differ slightly from previous ones.

### The manual on the size of an export — ADOPT (`e7c3703`)

**Upstream:** `docs/TagLab.html` tells the reader to keep a dataset export under Qt's 32767 px limit by
using a working area. The limit came from painting the labels with a `QPainter`; rasterising with
`cv2.fillPoly` (above) removed it, so the note now says that only the tile preview is skipped past that
size.

---

## Interactive segmentation

### The positive/negative clicks work area is sized to the machine — ADOPT (`a40c4b9`)

**Upstream:** a flat 9 MPixel ceiling on every machine — "the input size is too big".

That constant bore no relation to what the hardware could do: on a 24 GB card a 4096×4096 area
segments at full detail in 0.9 s and was being turned away. The limit is now derived from free
memory in two tiers. Up to what memory allows and no further than stays interactive, the work area
goes through the network untouched, exactly as before. Past that the input is scaled for the network
rather than the area being refused — `LimitLongestSide` resizes the input, moves the clicks with it
and scales the prediction back. The predictor already supported this; TagLab never asked for it.

| Why the interactivity ceiling is needed, not just the memory one | |
|---|---|
| 4096×4096 | 0.9 s |
| 5120×5120 | 18.5 s |
| 6144×6144 | 85.6 s, 41 GB host |
| 8192×8192, scaled path | 0.9 s, 4.5 GB |

Scaling is deliberately not used when the area fits at full resolution: on a real 3072×3072 area the
scaled and unscaled masks agreed on 1% of their pixels, so it is a way to get an answer where there
would otherwise be none, and the tool says so when it happens. Only the first click is affected,
since from the second onwards the predictor crops to the object it has found. Where free memory
cannot be determined, the old flat behaviour is kept.

### Memory is the wrong constraint without a GPU — ADOPT (`1174ab6`)

TagLab only ever looks for CUDA, so every Mac takes the CPU path whatever hardware it has, and there
the scarce resource is time, not memory. A 32 GB Mac has memory for far more than it has patience
for, so the previous commit alone would have let it attempt work areas taking minutes. The
full-resolution limit on CPU is capped at the 9 MPixels this tool has always used, and the scaled
path stops at 150 MPixels and asks for a zoom rather than appearing to hang.

| CPU first-click timings, 24 threads | |
|---|---|
| 1.0 MPixel | 1.2 s |
| 4.2 MPixel | 4.8 s |
| 9.4 MPixel | 12.1 s |
| 67 MPixel, scaled | 4.8 s |
| 151 MPixel, scaled | 8.4 s |

This commit also fixes the free-memory query on macOS, which does not define `SC_AVPHYS_PAGES`. It
was raising, being swallowed, and reporting memory as unknown — silently disabling the
reduced-resolution offer on exactly the machines that need it most.

On Apple Silicon this is overtaken by the next entry; it still applies to machines with no GPU.

### The AI tools use the GPU of Apple Silicon Macs — ADOPT (`69fe4d8`)

**Upstream:** every tool asks for CUDA and otherwise runs on the CPU.

The torch that `install.py` installs on a Mac already supports the GPU. `source/Device.py` picks the
device for all the AI tools and the automatic classifier (NVIDIA, Apple, then CPU), gives the memory
back when a tool is left, and words the failures. A setting turns it off.

| M4 Pro, 24 GB | CPU | GPU |
|---|---|---|
| Clicks, first click, 1.5 MPixel | 3.5 s | 0.4 s |
| Clicks, first click, 6 MPixel | 13 s | 2.2 s |
| SAM with clicks, preparing an area | 9.4 s | 3.0 s |
| SAM, all instances | 31 s | 15.6 s |
| Classifier, one 513 px window | 8.3 s | 1.5 s |

What those GPUs lack is worked around: 64-bit floats (map clicks are float64, as are the points of
automatic SAM) and adaptive pooling to sizes that do not divide the input (4-clicks). The clicks tool
runs the image and its mirror one after the other and SAM uses smaller batches, to keep memory down.
Also fixed, on every platform: the clicks tool kept the undo states of every segmentation since it was
started. Training is not covered and still runs on the CPU.

### The clicks tool can break a region into several — DISCUSS (`cfe093e`)

**Upstream:** editing a region with positive/negative clicks keeps only the part that overlaps it most,
and loses its note, attributes and group.

The parts it falls into are all kept, each a region with the class, note, attributes and group of the
original, except stray fragments and parts with a negative point on them. Matches with other maps pass
to the parts, and undo brings them back. An edit that comes to nothing no longer hides the region.

### Negative clicks on a Mac trackpad — ADOPT (`10b47c7`, `48b5ae3`)

macOS often reports a quick two-finger click as a left click, so Shift + right click, the negative
point, fails. Shift + Option + left click does the same; on by default on macOS only, with a checkbox
in the settings everywhere. With the Isolate Clicker, Shift + Option + drag paints instead (`68e2256`,
below), and Shift + right click removes a point.

### Small new regions are flagged — DISCUSS (`3c0f5c3`, `f81983f`)

When the regions made by one operation total less than a threshold (15 cm² by default) they are
selected, so one Delete removes them, and a short warning gives the total. It is the total that counts:
fragments of one coral that are each small but reach it together are left alone. Nothing is deleted by
itself. It can be turned off; the default suits our protocol rather than everybody's.

### Isolate Clicker: many corals at once — DISCUSS (`4c2944b`, `9f6c6d4`, `a47b46f`, `68e2256`)

Place a point on each coral, or drag a line across it to also tell its size, then run: all are outlined
with the network of the clicks tool, in a thread. That network zooms in on its result from the second
click on, which is why two clicks work so much better than one; here each coral is tried in windows of
several sizes and segmented again zoomed in, and the result the others agree with is kept. A linear
score, fitted on corals outlined by hand, tells which to put up for review and which are not worth
making; those keep their point, in orange. A line is outlined from its middle, so a dot follows the
middle as it is dragged, to land it on the coral (`9f6c6d4`).

| 900 corals of six plots, each plot scored by a fit on the others | IoU ≥ 0.7 | IoU ≥ 0.5 |
|---|---|---|
| The best single window | 61% | |
| Choosing among windows | 68% | 79% |
| With a line across the coral | 77% | 91% |
| A seventh plot, never used | 78% | 82% |
| A plot of branching *Acropora* | 38% | 50% |

> **Not for branching corals**, as the last row says. The best window there is for each coral would
> give about 82%, so what is left is mostly the network's and not the choice's.

About 0.4 s a coral on an M4 Pro. Outlines keep off each other and off the regions already there. A run
is one step to undo, which brings the points back; the points are written to disk as they are placed.

The orange points, those that gave no outline, are the first thing the review (below) goes through,
whatever tool is in use (`a47b46f`): they are easier to outline with the clicks tool than with another
run. Each is marked with a ring and a cross, and its line; a region over it counts it off, and *Not a
coral* removes it. Those outlined since are dropped when the tool is opened or run, so they are not run
again under a region that is there now.

A crescent, a ring or a coral bent around something has its middle out of it, so a point or a line
misses it or gives the wrong shape. Shift + Option (Alt) + drag paints a stroke along it instead
(`68e2256`); a point and a line work as before. The coral is outlined from the point halfway along the
stroke, which a dot shows while painting, with clicks spread along it, in windows the size of its span.

| 346 corals of four plots; IoU ≥ 0.7 (≥ 0.5) | Point | Line | Stroke |
|---|---|---|---|
| 226 not compact (area < 0.75 of the convex hull) | 44% (68%) | 37% (62%) | 76% (96%) |
| 120 compact (≥ 0.9) | 79% (88%) | 85% (96%) | 78% (92%) |

The strokes were drawn along the middle of the hand outline, so they are steadier than a hand. The
score that picks what to review was fitted on lines, not strokes.

### Seed from Timepoint: the same corals on a later map — DISCUSS (`461747e`)

The outlines of another timepoint are shown over the map and fitted to it as with a free transform
(scale, stretch, distort, move, rotate), or automatically. Running outlines each colony again from its
old outline, with its class, its id where free, and a match to the old region.

The automatic fit compares the relief of the two DEMs: matching the images does not work, since a reef
changes too much between surveys. Of three pairs of surveys two were fitted, one of them 250 px off to
within about 10 px in 3 s; the third it declined, and needs fitting by hand.

How the network takes to a colony says how likely it is to be alive. Those that seem dead get no
outline, stay on the map in red and are recorded as dead. Pieces of a colony that has broken up become
a group, matched as a split, and are put up for review.

> **Dead is a flag to check, not a verdict.** On the pair where it worked best, scored partly on data it
> was fitted on, 80% of survivors were outlined again (median IoU 0.94) and 87% of the colonies that
> were gone were called dead. Fitted on one reef and tried on another it caught 90% and 24% of the dead,
> and called 17% and 5% of the survivors dead. Fragments were tested on only 23 broken-up colonies.

### Reviews that resume, with any tool — DISCUSS (`8e00a1c`, `a9c6462`, `d2e9a8f`, `1b71cac`, `4884a59`)

What the tools above put up for review, and how far the review has got, is kept in the metadata of the
map, so it is saved and recovered with the regions it is about. `V` shows the next from any tool,
`Shift+V` the one before. A region counts as reviewed once the review moves on from it; if the view has
gone elsewhere, `V` comes back to it first. A new run adds to an unfinished review, and undoing one
takes away its own regions only. Entries carry a position as well as an id, because ids are recycled.

The second commit takes the review out of the tools, of which one can be in use at a time: it has a
button and a panel of its own, and draws from all of them. Outlines can so be edited as they are
reviewed. It waits for an edit to be confirmed, and the pieces a region is broken into come next. Small
corals are shown at 100% at most (`d2e9a8f` capped the zoom at 200%, `4884a59` at 100%), and with split
screen one map is reviewed, the other being there for reference.

---

## Classification

### Identify Corals: a class for regions already outlined — DISCUSS (`65e4fb3`)

The automatic classifier makes outlines of its own. This gives a class to those there are, and leaves
the uncertain ones alone.

A DINOv2 network (ViT-B with registers; its Apache-licensed weights, read by our own code, nothing to
install) describes the whole outline and up to three details of it at a fixed scale. Small classifiers
on top give a probability to each of 23 Caribbean species, trained on about 15,000 outlines of nine
sites, the same colony at several dates counting once. The colours of each map are stretched first.
Below a threshold a region is left without a class; species of a genus that cannot be told apart get
the genus. It can also learn from the regions of the map that have a class, never from its own answers.

| Sites held out one at a time | Given a class | Of those, right |
|---|---|---|
| Never seen, at the default threshold | 58% | 95.6% |
| After learning from 50 to 150 regions of the map | 73% | 95.6% |
| Never seen, every region given its likeliest class (sites averaged) | 100% | 82.6% |

> **The average hides the rare species.** Classes with few examples are mostly left to the user, but
> when one is given a class it is usually that of a common lookalike (*Millepora alcicornis* as
> *A. cervicornis*, *Agaricia fragilis* as *A. agaricites*). The *Orbicella* of some surveys of one
> site, labelled under another convention, were trained on and scored at genus.

Those left are reviewed one by one, with the likeliest classes as buttons, and the guesses are shown in
AI Suggestions. Matched and grouped regions share one class. A run is one step to undo. A map of 1,187
regions takes about 50 s on an M4 Pro. The classes are ours: elsewhere it needs training on local data,
and `models/coral_identifier.pth` (183 MB) is not in the repository.

### Classes, and links, from another timepoint — DISCUSS (`ef10d40`)

The colonies of an earlier map say what most regions of a later one are, once it is known which is which. A
region is linked with a colony that it lies mostly on, or that lies mostly on it (30% of either); one on none,
with the nearest within 2 cm, if it lies mostly along the old outline and the colony has lost tissue, which is
what partial mortality leaves. What misalignment is left is found by correlating images of the regions of
the two maps. The links are stored as matches.

A linked region takes the class of its colony unless the network gives that class less than 2%; then it is
left to the user. The other regions are identified with the mix of classes of the earlier map as a prior
(to the power 0.5).

| Held-out sites | |
|---|---|
| Unlinked: filled in at the default threshold, without and with the prior | 62% → 74%, 96% right |
| Linked: right classes questioned / classes of another genus caught | 4% / 86% |
| DCYL 2022 → 2025, working area: regions linked, given the class of 2022 | 510 and 498 of 683 |
| ...of which the network's own first guess agrees | 93% |

> **The links were not measured against links made by hand.** The hand-matched maps here are of branching
> *Acropora*, broken into dozens of pieces tens of centimetres apart, some on maps 0.8 m out of
> alignment, and one set matches groups of colonies with groups. Those near a colony were checked by eye.

### Changing the class of many regions froze the window — ADOPT (`9c9762c`)

**Upstream:** `QtTablePanel` goes through every row with `iterrows` each time a region changes class.
For 629 of 1,187 regions that took 17 s, and the information panel was rebuilt each time too. The row is
looked up and the panel shows the last change only: about 1 s.

### Point-count mode, with codes of its own — DISCUSS (`743b7af`)

**Upstream:** a point is labelled from the data table — `↓` to step, `A` to give it the class chosen in
the labels panel, and the dictionary scrolled to change class (`5f2f776` made that work at all).

That is slow for hundreds of points, and point-count categories (turf, CCA, sand…) are not the coral
classes the regions are outlined with. Point-count mode (`P`) steps through the points on the map and
gives each a code with one key: the code's letter, or its button in the panel, assigns and moves on;
`]` skips, `[` goes back, `Esc` ends it, and `Ctrl+Z` undoes. Points are visited along rows of
alternate direction so each step is short, already-coded points are skipped unless asked for, region
fills are hidden while counting, and the place reached is kept in the map's metadata.

The codes are read from a tab-separated file of the installation (`dictionaries/point_codes.tsv`:
code, name, group, key, colour), not from the project's dictionary, so one project holds both its coral
classes and its point codes without switching dictionaries. A point keeps its code as its class name,
which stock TagLab reads and exports as it is; it only draws such points red. The code keys exist
only in the mode, so no shortcut changes outside it.

---

## Sampling and working area

### Point sampling over the whole map, excluding nodata — ADOPT (`99af0da`)

**Upstream:** points can only be placed inside a rectangular sampling area.

When a map has already been exported cropped to a region of interest, drawing a second rectangle
inside it is redundant, and no rectangle fits a region of interest that is not a rectangle. A fourth
mode spreads points over every pixel carrying data. Validity comes from rasterio's `dataset_mask`,
which covers an alpha band, a nodata value and an internal mask alike, and reports everything valid
when the file declares nothing — so a 4-band ortho, a GeoTIFF with a nodata value and a plain JPEG
all work with no special casing.

The mask is read decimated and eroded by one cell, so a point accepted against it is still inside
the surveyed area at full resolution. Cell size is derived from the area carrying data rather than
its bounding box — otherwise asking for 1000 points on a map that is 60% data yields about 600.

| Real ortho, 1000 points requested | |
|---|---|
| Grid / Random / Stratified | 1009 / 1000 / 995 |
| Landing on valid data, scored against an un-eroded mask | 100% |
| Mask read for 37268×38950 | ~1 s |

### A randomly placed, randomly angled working area — DISCUSS (`0cd7cd0`)

A second way to set the working area: give a size in metres and drop it on the map at a random
position and a random angle, the way a transect is laid on a reef. This is the one addition driven
purely by our survey design, so it may not be wanted upstream — but the rotation groundwork
underneath it is reusable.

`Project.working_area` is still `[top, left, width, height]`, with a new `working_area_angle`
turning it about its own centre. Zero — and any project saved before the field existed — means the
rectangle it has always been, so old projects load unchanged. What is inside the area is decided
exactly rather than by the enclosing box: `workingAreaContains` rotates the point into the area's
own frame, and the region and point filters use it.

> **One boundary worth knowing.** Operations that must cut a rectangle out of a raster —
> classification, the label map as an image and the CoralNet tiles — use the enclosing box and so cover
> slightly more than the rotated area. What is counted or exported is decided exactly. This was not so
> before `10a8047`: the shapefile, Reef Archive, CoralNet, DXF and SVG exports, the clipped DEM, the
> histogram, the selection, the sampling and the background region used the area before it is turned.

---

## Covering a map

### A guided sweep, and what has been looked at — DISCUSS (`14b5cc5`, `23483bd`, `43c574e`, `f319ae6`)

The working area (rotated or not) or the whole map is divided into cells, gone through one by one, back
and forth, while any tool is in use. `Tab` marks the cell done and moves one cell on, `Shift+Tab` one
cell back, whatever the state of the cell they reach, so going back to look again and then on does not
skip anything. Cells can be flagged; Next not done goes to the next cell to do, or flagged, when `Tab`
would not. Those without imagery are left out. The panel has a Start over button once a cell is done,
which asks first. `Tab` marks nothing
when the view is not on the cell, and is left alone in text fields. Progress is in the metadata of the
map, and the map preview shows it.

Apart from that, what has been in view, standing still, at a given zoom or more counts as looked at; the
rest can be shaded and visited. That is written outside the project, since looking does not change it.

### Regions across the border of the working area — DISCUSS (`9aafaf1`)

**Upstream:** the data table export has the regions entirely inside the working area, by their box.

It can have instead those with any part inside, judged on their outline and with the area at an angle. On
one map 834 regions instead of 788. The area exported is that of the whole region.

---

## Regions and colonies

### Merging separated regions produced a broken region — ADOPT (`d49bd16`)

**Upstream:** `Annotation.union` paints the selected masks into one array and rebuilds a blob from
it. It returns `None` only when that mask is entirely empty, so the `"blobs are separated"` branch
below it cannot be reached — and it has no message attached in any case.

The merge does not refuse separated regions. It accepts them and corrupts the result. A blob
carries a single outer contour, so `createContourFromMask` keeps whichever piece has the largest
bounding box and files the rest as *inner* contours — holes lying outside the contour they are
holes in. The area is measured from the mask and so counts every piece, leaving a region whose
stated area is larger than the geometry anyone reads back.

| Merging a 60×60 and a 40×40 region 300 px apart | |
|---|---|
| Reported area | 5200 |
| Area enclosed by the contour | 3600 |
| Bounding box | covers only the first piece |
| Centroid | open water, between the two |
| With three pieces | 22% of the region missing from the geometry, area still whole |

`union` now returns `None` when the painted mask is more than one connected piece, and says so.

Connectivity is edge-wise rather than corner-wise. Two regions meeting at a single corner are one
piece by the looser rule, but the contour tracer still walks them as two rings — allowing them
reproduced exactly the same broken result, measured, before settling on the stricter rule.
Overlapping regions, regions sharing an edge and runs of several touching regions all still merge,
and a region with a hole keeps it: the two halves of a holed square merge to area 3200, contour
mask 3200, one inner contour.

This one is worth taking regardless of anything else here.

### Labelling can be undone — ADOPT (`d8c8249`)

**Upstream:** double-clicking a label saves no undo step, regions linked on other maps record their new
class as the old one, and Ctrl+Z does nothing else while the 4-clicks tool is active.

Undo and redo cover the class of regions and points however it is changed, links included, and
grouping. Renaming a class keeps the history in step, and undo does not bring back a class that was
deleted. The preview of new and edited regions is also the same in all the clicks tools, a faint tint
in place of a dense pattern.

### Breaking the links that share a class — DISCUSS (`ee644cd`)

Linked regions share a class, which is wanted until they are linked wrongly: two regions matched with
the same one of another map cannot be told apart, and ungrouping does nothing about it. `L` breaks the
links of the selected regions, group or matches, asking which if there are several; the rows left are
put right (a split of two becomes a plain match) and it is one step to undo.

Also in this commit: a group shares its class where there are no matches, and a region edited with the
clicks tool no longer loses its genet, which had cut it off until the genets were next worked out.

### Automatic matching by nearness, flagged and reviewed — DISCUSS (`f8b7361`)

**Upstream:** automatic matching clears the table and matches regions of the same class, Empty aside,
that overlap by 60% of the smaller, in the coordinates of each map. A colony that was misclassified,
lost tissue at its edge, or moved with the alignment of the maps is called dead on one and born on the
other, and nothing says so.

Matching uses the links of `ef10d40`: overlap of 30% of either region, or else the nearest colony
within a gap (20 mm by default, which can be set), on maps placed by their georeferencing and
correlation. Classes need not agree. It can keep the matches there are and add the rest, a region still
joining a match it belongs to, or start over. What it finds is flagged: classes that differ within a
match, the region of one class among others being named as the likely mistake; a match by nearness with
another colony less than 10 mm further; an unmatched new colony of 100 cm² or more; and an unmatched old
one of 25 cm² or more inside what was outlined on the new map. On two hand-matched pairs of maps it found
530 of 532 and 527 of 534 of the matches, in about a second.

The flagged matches are under "To check" in the filter of the comparison table. With split screen and
the matching tool, `V` and `Shift+V` go over them in the order of the table, which follows: both maps
are centred on the match, an unmatched colony is outlined on the other map where it should be, and the
match can be given one class, unmatched, or put right with the selection and Space, which stays on it.
Clicking a row moves the review there. Where it has got to is kept with the map, by region, so sorting
and edits do not lose it. Matching, unmatching and automatic matching can be undone.

### Unmatching called the new regions dead — ADOPT (`dcabf79`)

**Upstream:** `Correspondences.deleteCluster` adds the regions of the later map that it unmatches as
`dead`; they are `born`.

### Regions copied from another timepoint — DISCUSS (`4f29345`)

File > Import > Regions From Another Timepoint copies regions as they are, offset by the
georeferencing of the maps, or where there is none between maps of equal size and resolution. Ids are
kept where free, group keys are remapped so they cannot join unrelated groups, and it is one step to
undo. Optionally the copies are matched to the originals.

### Grouping pieces of one colony — DISCUSS (`d9e15c4`, `cb54218`)

A colony often branches or buds into pieces that do not touch, and each piece is its own region
with no way to say they are one coral. Across timepoints the genet covers this, being the connected
components of the correspondence graph; a single-timepoint project has no correspondences, so every
region stands alone.

Group is the missing half of that same idea rather than a second one. `Blob.group` holds a key
shared by pieces of one colony within a map, and `updateGenets` seeds its union-find with those
links alongside the correspondences, so a colony reads as one genet whether its pieces were related
across time or within a single map. Select the pieces and press `G`; `shift+G` takes them out
again.

Three decisions worth your scrutiny:

- **The link is saved, not the genet.** Genet ids are positional — recomputed on load and
  renumbered whenever the set of regions changes. We measured this: deleting one colony from a
  two-timepoint project renumbered 7 of the 9 survivors, and `genet 4` came to mean a different
  colony than it had before. So a genet id cannot carry a grouping.
- **The key is the lowest member id, chosen once and then left alone.** `getFreeId` hands out the
  lowest unused id, so ids are recycled after a deletion; a key that recomputed itself would
  eventually be claimed by an unrelated region that inherited the id. That case is checked for and
  tested.
- **The isolate count is not stored.** It is the number of members a genet has in a map, counted at
  export, so it cannot fall out of step with the regions the way a saved integer would. It appears
  per map in the genet CSV next to the class, id and area already there.

We considered instead making a blob multipart, so that separated pieces could genuinely merge into
one region. We think that is the wrong trade: it would mean reworking the contour representation
and everything reading it, the edit tools would collapse a multipart region back to one piece on
the next edit, and it destroys the per-piece areas that a colony-level analysis can always derive
but never recover.

Pieces of one colony cannot be two species, so grouping settles the class. Unclassed pieces take
the class of the classed ones with no prompt; where genuinely different classes meet, the choice is
put to the user, restricted to the classes actually present, and cancelling changes nothing.

> **Note the keybinding.** `G` toggled the grid; that moves to `Ctrl+G`. And `Blob.group` is a new
> saved field — absent in older projects, which read as ungrouped, but projects written by this
> build carry it.

Also in this commit: the genet CSV was written without `newline=''`, putting a blank line after
every row on Windows.

A later commit, `cb54218`, keeps "nan" out of the Group column for new regions.

---

## Panels

### The data panel formatted cells by position — ADOPT (`5fd62a2`)

**Upstream:** the table model formats by column index — column 0 is the id, 3 and 4 are
measurements.

Adding a column to that table shifts every column after it into someone else's formatting rule.
Inserting Group at position 1 moved `Class` into a slot that formats floats, and drawing the first
row raised `TypeError: '>' not supported between instances of 'str' and 'int'`. The lookup is now
by column name, so a rule travels with its column.

We hit this because of our own change, but the fragility is upstream's and the next column added
would hit it too.

### The labels panel gave its space to the coverage — ADOPT (`3b0f277`)

The counts and the coverage were sized to their contents, which let them take whatever they asked
for and left the class name whatever remained. In a docked panel that came to 68 px of 469, so
class names read `"Unknow..."` while the coverage had 149 px for a six-digit number.

| Column | Before | After |
|---|---|---|
| Visibility | 25 px | 35 px |
| Class | 68 px | 197 px |
| #R / #P | 66 / 67 px | 49 / 50 px |
| Coverage | 149 px | 102 px |

The heading `"Coverage"` is wider than any figure beneath it and was setting the column width on
its own, so it is displayed as `"Cov."` — the column in the table keeps its name. The three numeric
columns are draggable rather than fixed, so an unusually long figure can still be widened to read
in full. Widths come from the header font rather than being written in pixels, so a different font
size or display scaling moves them together.

### The labels panel icons were undersized and left-aligned — ADOPT (`2fcd8b0`)

Two separate causes, neither of them the column width.

The icon files are mostly empty space: the eye is drawn across 46% of the width of its canvas and
32% of the height, the cross across 26% of each. Scaling the canvas to a given size therefore draws
a mark far smaller than that, and draws the two at visibly different sizes — the cross about half
the eye. Both are now cropped to their opaque bounding box before being scaled, measured from the
alpha channel rather than written down.

The size was a literal 20 px, which is small on a display rendering text at 34 px. It now follows
the header font like the column widths. Together these take the eye from 9 px of visible ink to 20,
and the cross from 5 px to 20, the two now matching.

Centring needs a delegate: `TextAlignmentRole` aligns the text of a cell and not its icon, so both
icons sat against the left edge whatever the alignment said. The delegate lets the style draw the
cell as usual, selection and all, with the icon suppressed, then places the icon in the middle of
it.

Also stops handing back a pixmap with a live `QPainter` still attached to it, which the old drawing
code did on every repaint.

### The window and tools fit a laptop screen — ADOPT (`3fd8922`, `48b5ae3`)

**Upstream:** the right-hand panels have a 500 px minimum and the header about 1300 px of them, so the
window cannot be made narrower than 1902 px and overflows a 1512 px display, with panels that cannot be
resized. The minimums are lower, and the tool icons are sized from the density and height of the screen.

### Margins, scrollbars and tooltips — DISCUSS (`acbda7c`, `33fd44b`, `c04fb48`)

The native macOS scrollbar is an overlay that covered the end of the last column of the labels table;
all scrollbars now share one look and take room of their own. Tooltips have an explicit style: on
Windows they came out white on a light ground. Our first version of the scrollbars could crash at quit,
in 2 of 8 tries: `c04fb48` is needed with it, and none of 16 failed after.

### Point marks and id labels follow the zoom — DISCUSS (`ddadf33` to `bebbbde`)

**Upstream:** both are drawn in scene units. On a 40000 px map zoomed to fit, a point mark is a quarter
of a screen pixel; zoomed in it is half the window.

They now ramp with the logarithm of the zoom: a mark from 6 px zoomed out to 34 px zoomed in. Ids are
drawn in screen pixels, shown only once the marks are large enough, with a buffer behind the glyphs,
which takes their contrast over bright sand to 4.6:1 or better. The zoom, the visibility of the class
and the ids toggle go through one predicate; they used to overrule each other. Eight commits, best taken
together: `ddadf33`, `43920e7`, `a6589bc`, `846bdff`, `dca74f2`, `a87b70b`, `503b473`, `bebbbde`. 5000 points cost 19 ms for a zoom step and nothing for a pan.

### Four-letter coral codes — DISCUSS (`7ac985c`)

Display only: ACER for *Acropora_cervicornis* in the labels panel, the full name in the tooltip, and
the full name where codes clash. Names in projects and dictionaries are unchanged.

### The Help window — ADOPT (`07b8dc4`, `744e8f4`)

It lists the keys there are, and takes the size its rows need: a fixed height clipped their text.

### The how-to of a tool folds once it is used — DISCUSS (`8f265bb`)

The usage of an outlining or editing tool takes a good part of the view, and stays there. It is open
until the first operation that can be undone, then folds to the name of the tool and a `?` that opens
it again; opened that way, it stays open. Tools used once start folded in later sessions. Isolate
Clicker, Seed from Timepoint and Identify Corals already hide theirs when they start.

---

## Co-registration

Five defects in the alignment tool, found bringing a second timepoint into a project. All of
them bite harder the larger the map is, which is probably why they have survived.

### It ran out of memory on a large map — ADOPT (`131cde8`)

`Image.__updateChannel` padded the map, shifted it back by the padding, then rotated and
translated it. That is three full-size copies, and the last two are `float64` because that is
what `skimage.warp` returns whatever went in. Four bands at 26165x28364 come to 22.1 GB each,
and the cast back to the map's own dtype only happened at the end, after both had been built.
Confirming an alignment on a 28000 px map died in numpy asking for 22 GB in one allocation.

The two transforms compose into one, so there is now a single resampling rather than two — the
map was being interpolated twice, which blurred it as well as costing the memory. Applying that
single affine a band at a time, into an output of the map's own dtype, holds two bands instead
of the whole map.

| 12000x11000 map, 13600x12900 output | |
|---|---|
| Old, per allocation | 5.2 GB, and it built two |
| New, peak above baseline | 0.70 GB, 4.3 bytes per output pixel |

Verified identical to the code it replaces at rotations from -33 to 180 degrees, with and
without translation and borders. End to end the two differ by at most 1, because the old code
truncated the float back to uint8 where this rounds.

One detail that matters: a band read on its own carries a two pixel margin. Bilinear sampling
just outside the data has to blend with the padding the way it did when the padding was really
there; with nothing to blend against it returns the fill value and eats a pixel off every edge -
94 pixels of 3996 in the case that caught it.

### The co-registered map was clipped to the original canvas — ADOPT (`9591444`)

The borders the new raster is grown by came from the bounding box of the map's **regions** after
transforming them. A map being brought in to be co-registered has no regions on it yet, so that
box starts at 1e9, collapses to a rectangle of negative size, and drives all four borders to
zero. The rotated map is then written into a canvas the size of the original and everything the
rotation swings outside it is lost. Even with regions on it the corners of the map reach further
than they do.

The borders now come from the four corners of the map, transformed the same way, with the
regions kept in the union in case any sit outside it, and rounded outwards.

| 3000x2400 map, rotated 12 degrees and shifted | Borders | Corners kept | Map retained |
|---|---|---|---|
| Regions only, none present | 0, 0, 0, 0 | 2 of 4 | 73.4% |
| Map corners included | 0, 574, 714, 0 | 4 of 4 | 100% |

On a 40000x38000 map at 3 to 25 degrees, one to three corners used to fall outside the canvas.

### A coarser DEM was moved by the wrong amount — ADOPT (`48071fe`)

This one only bites once a DEM is allowed its own resolution, so it pairs with `73bb9f5` above.

The alignment is expressed in ortho pixels - the borders, the translation and the geotransform
stamped on the result all are - and every channel was handed those numbers as they stood. A DEM
four times coarser was therefore moved four times too far, grown by four times too much, and
given the ortho's pixel size. It landed a long way from the map it had just been aligned to, and
the compatibility check refused it with "the DEM only covers 9% of the map" - the check doing its
job on a channel that had been mistransformed.

Each channel is now moved by the same ground rather than the same count of pixels. A channel on
the ortho's own grid spans one and comes out exactly as before. The copy also took its width and
height from whichever channel happened to be last round the loop, so a coarser DEM redefined the
pixel grid the annotations live in; only channels on the ortho's grid set it now.

On a 3000x2400 ortho at 2 mm with a 750x600 DEM at 8 mm: the DEM comes out 894x778 against the
ortho's 3574x3114, the ratio of four it started with, covering 99.9% of the aligned ortho with
origins agreeing to half a DEM pixel.

### Aligned copies were written uncompressed — ADOPT (`27ea9cb`)

Whatever they were made from. On a JPEG-compressed orthomosaic that turns a 41 KB map into a
20 MB one, and a co-registration produces two of them. The source's compression, tiling and
interleave are now carried across; anything the driver will not accept for the data being
written is dropped and the write retried, since JPEG cannot hold a float DEM.

Worth knowing if you adopt this: GDAL reports JPEG with a YCbCr colour space as `YCbCr JPEG`,
which is not a name the writer takes, so the two halves have to be given separately. The
original JPEG quality is not recorded in the file, and the map is resampled and so re-encoded
whatever happens, so 90 is used where nothing says otherwise.

### The preview was black on a large map — ADOPT (`5ed5d6e`)

The preview shown before confirming uploads both maps as OpenGL textures at full resolution. A
map past the card's maximum texture size cannot be uploaded - the texture comes back empty and
there is nothing to sample, so the preview showed black with only the markers drawn over it. The
viewers in the earlier stage of the tool are ordinary raster views and were never affected,
which is why only that window went dark.

The textures now get a copy no larger than 8192 px, and no larger than the limit the card
reports. Nothing else moves: the preview samples in normalised coordinates and is handed the
real map sizes separately. The copy is point-sampled rather than going through `QImage.scaled`,
which on an ARGB32 map converts the whole thing to premultiplied form first.

---

## Displaying a map

### Colors adjusted as a map is shown — DISCUSS (`86339fe`)

Each channel is stretched between its 1st and 99th percentile and its middle tones are brought to those
of the others, fitted to the whole map or to what is in view (and 3 m around it), at a chosen strength;
brightness and contrast too. The settings are of each map. A label says when colors are adjusted, and `O`
shows those of the map, to compare.

`QGraphicsBigImageItem` puts the pixels it is about to draw through a table, those of the image when they
are shown large and of the screen when they are shown small. Nothing is written and the tools read the
map as it is. On a 29699×23922 map the range takes 18 ms once, or 1.4 ms when it follows the view, and a
frame 1.8 ms instead of 1.0.

> **Not for judging bleaching.** A stretch makes pale corals paler; the panel says so.

---

## Displaying a DEM

### It cost 52 bytes a pixel — ADOPT (`2f2a759`)

Against the 8 the result is actually kept in. Everything existed full size and in floating point
at once: a cast copy of the elevations, the two gradients, the surface normal, the shading
before and after `nan_to_num`, the depth index, the coloured image, that image again multiplied
by the shading, and a fourth copy on the way into the QImage.

Rendering into the buffer a band at a time drops it to 11, and is quicker. The bands overlap by
a row so the gradient at a seam is the gradient it would have had in one pass, and the buffer is
the same kind the RGB channel allocates - backed by a scratch file once it is large enough.

| 9000x8000 DEM | Before | After |
|---|---|---|
| Peak | 52.2 B/px | 11.3 B/px |
| Time | 4.3 s | 3.0 s |
| Held afterwards | 8 B/px | 8 B/px |

One trap worth passing on: the depth percentiles the ramp is stretched over tolerate a strided
sample, but the gradient reference an unreferenced DEM is normalised by does not - striding
smooths the field and reports a gentler slope than the DEM has, which came out as a visibly
different image. That one is taken from full-resolution bands spread down the raster instead.

Checked against the previous renderer on georeferenced and unreferenced DEMs, with and without
nodata, taller and shorter than one band: no pixel differs by more than 4 of 255.

### Nodata was painted instead of left clear — ADOPT (`3d64843`)

A DEM was built as an `RGB32` image, which has no alpha to respect. Nodata was already being
written with an alpha of zero, and `RGB32` painted it black rather than letting the background
through the way an RGB map's nodata margin does. It is an `ARGB32` image now.

The same commit fixes a worse version of this after co-registration. The transform filled
everything outside the map with the channel's nodata value, but a channel only learns that value
when it is first displayed and holds `None` until then, so an alignment run before ever opening
the DEM filled with zero instead. Zero is a plausible elevation, and a shallow one against a
reef at eight metres, so the depth ramp coloured the whole margin at its shallow end. The fill
and the nodata the copy declares now come from the file being transformed.

> **A DEM aligned before this fix carries zeros rather than nodata** and will still show them.
> Those copies have to be made again; the fix cannot repair what is already written.

---

## Reporting

### A statistics report as a PDF — DISCUSS (`cb70294`, `1a86d54`, `24c1d35`)

Export > Export Statistics Report: what the orthomosaic and the DEM are, rugosity, point counts with
Wilson intervals, and regions by class. The plot area is counted from the pixels that carry data; on the
test scene 11.61 m² of a 20 m² raster. Where a working area is set everything is measured inside it,
rotation included. Rugosity is checked on planes at 30°, 45° and 60°, to seven figures. It uses
matplotlib, already a dependency.

> **Rugosity is read off the height field**, one surface per location, so it sits below figures derived
> from a mesh and is not comparable with them. The page says so.

---

## Workflow and correctness

### Labelling a list of points from the keyboard — ADOPT (`5f2f776`)

**Upstream:** stepping between rows needs the data table focused, but `QAbstractItemView` consumes
every letter for its type-ahead search, so `A` never reaches `TagLab.keyPressEvent`.

Clicking the viewer to make `A` work then handed the arrow keys back to the viewer, which panned the
map instead of advancing to the next point — so labelling a list of points from the keyboard was not
possible at all. The table now ignores unmodified letters and digits so they propagate to the main
window, and the row selection survives assignment, so `A`, `↓`, `A`, `↓` works straight through.

Navigation is untouched: arrows, Home/End, Page Up/Down, Tab and Space still reach the table, as
does anything with Ctrl or Alt held. Checked key by key against a stock `QTableView`. The only loss
is the table's type-ahead search, which the panel's Search Id box already covers.

### Ask to save only when something has changed — ADOPT (`c74d13f`)

**Upstream:** closing asks whether to save whenever the project has a filename — so it asks every
time, including immediately after a save.

Rather than marking the project dirty from the many places that mutate it, where one missed call
loses work, the project is compared against the one last written or read using a hash of the same
serialisation `save()` performs. That answers the question directly — would the file on disk differ
— so no edit can be missed. `Project.serialize()` is split out of `save()` for this, and
`fingerprint()` hashes as it goes rather than building the whole string.

Two data-loss bugs fall out of the same change. A project that had *never* been saved was not asked
about at all, so a whole session could be closed away without a word; it is now asked about, and Yes
routes to Save As. And answering Yes then cancelling Save As no longer closes and loses the work.

The check costs roughly 1 second per 1.5 million contour points — about 2.5 s for 4000 regions —
once, at close, under a wait cursor.

### Ask before opening a project over unsaved work — ADOPT (`ae4379d`)

**Upstream:** File → Open and the recent-files list replace the current project without a word.

A session of unsaved annotation could be lost by picking the wrong file. The guard sits in `load()`
rather than `openProject`, so both entry points are covered by one check, and it runs before
`resetAll()` so cancelling leaves the project untouched. Importing annotations is deliberately left
alone — it merges rather than replaces, so there is nothing to lose.

### Autosave ended the program, and nothing read it back — ADOPT (`9300fbc`)

**Upstream:** `autosave` raises in the slot of its timer for a project that was never saved, which ends
the program. The settings dialog reads the wrong key at startup and writes 0 back, so the setting is
never remembered. Nothing ever opens an autosave.

A project that was never saved autosaves too, and a failure is logged. Opening a project with a newer
autosave, or starting after losing an unsaved one, offers to recover it. Project files are written
beside and moved into place, so that a failed write leaves the old one whole. The autosave is written
only when there are unsaved changes and removed when there are none.

### Moved map files are found by themselves, and the others asked for by name — ADOPT (`bf7a03b`)

**Upstream:** the paths of a project's map files are stored relative to the TagLab folder (absolute, for
another drive on Windows), and checked against the working folder, so moving the project, its maps or
TagLab, or starting TagLab from another folder, loses them. Each is then asked for in a file picker that
opens on the TagLab folder and says which file it wants only in its title, which macOS does not show; the
first is always the image of the first map, which nothing says. Cancelling it, or a missing
georeferencing file, stops the project from opening.

The format is left as it is. A file that is not where its path says is looked for beside the project
file and up to three folders above it, under the end of its old path (so an `imagery/` folder beside the
project is found too), and around each folder where another file of the project was found: a project
copied with its maps to another disk or computer opens without a question. Of our eleven projects,
five made on Windows (`D:/PIMS Dropbox/...`) now open on a Mac without one. What is still missing is
asked for one file at a time, with a message first that names the map (its number, name and date), the
kind of file (image, DEM or georeferencing file), the file and where it was last; the picker starts in
the project's folder with that file's name as the first filter. Once one is shown, the others are looked
for around it, as before. *Skip* and *Skip all* leave a map without its file, and the project opens. A
project whose paths were changed counts as changed, so saving keeps them; one whose files are where it
says is left exactly as it was. TagLab makes its own folder the working folder at startup.

### Opening a project failed now and then — ADOPT (`79e9a4f`)

**Upstream:** `connectProject` connects `blobClassChangedByGenet` to the viewers with `UniqueConnection` and no
guard. PyQt now and then takes the connection to a new project for the one to the project it replaces, and
raises: the loading stops half way with "Could not load the file", and the panels are left connected to
nothing. Two runs in four of a test did. It is let be when it is there.

### The maps of a closed project stayed in memory — ADOPT (`e5edfc3`)

Opening another project kept the decoded maps of the one before until TagLab was closed. They are now
released, once the viewers have let go of them; those of the open project are all kept, so switching
timepoints stays quick.

### Keyboard shortcuts crashed without a map — ADOPT (`7cb0c90`)

**Upstream:** the buttons of the tools are disabled while no map is open, but not their keys: 9 (ruler)
asks a map that is not there for its pixel size. Select All and Invert Selection crashed too.

### Grid cells at the edges could not be marked — ADOPT (`807ee09`)

**Upstream:** `Grid` checks rows and columns counting from 1 where they count from 0, so the top row and
left column cannot be marked, and a click just past the bottom or the right edge raises. The U key has
no check at all.

### Split screen: the second viewer stuck on Pan — ADOPT (`87e8477`)

**Upstream:** a hidden viewer ignores `setTool`, so a tool chosen before split screen is turned on never
reaches the second viewer, and clicks on it do nothing.

### The grid reappeared with its checkbox off — ADOPT (`6efa534`)

Giving a viewer an image always showed the grid, and only some callers hid it again. The viewer now
remembers.

### The Delete key of a Mac — ADOPT (`c967959`)

It is Backspace to Qt, so deleting regions took fn+Delete. Both work, on macOS; text fields are left
alone.

### Console warnings, one of which was a real defect — ADOPT (`79f6ce2`, `b9d3a76`)

`undrawAnnPoint` called `scene.removeItem` on all four of a point's graphics items with no check, so
a point that had not been drawn — or was being undrawn twice — printed
`QGraphicsScene::removeItem: cannot remove 0-item` four times. `drawPointAnn` had the matching
problem: it removed `id_item` under a guard that only tested `cross1_gitem`, then rebuilt it without
clearing.

The rest were library noise: `weights_only=False` on all ten `torch.load` calls, `indexing='ij'` on
the distance-map meshgrid, the Albumentations update check disabled, and two files left open at
startup. The overflow in the 4-clicks sigmoid is suppressed rather than rewritten — `scipy.expit`
was measured against the current expression and flips about one thresholded pixel in eighty million,
which is not worth moving anyone's published numbers to silence a warning.

### The DEM view, coloured by depth — DISCUSS (`a09704b`)

**Upstream:** a global min/max greyscale ramp.

That is unusable when the raster spans metres of depth and the structure of interest is centimetres
— local contrast measured 1.83 grey levels against 40.25 for hillshade. The DEM is now drawn as
Metashape draws it: depth through a blue-to-red ramp with hillshade multiplied over the top, since
colour alone cannot show structure at this scale and shading alone cannot show depth. The ramp is
stretched over the middle 96% of depths so one spike cannot flatten it, and shading has an ambient
floor so colour still reads on faces turned away from the light. Pixels with a valid depth but a
nodata neighbour are lit flatly rather than left dark, which stops the survey boundary being
outlined in black.

This is a display default, hence flagged.

---

## Fork-only — do not merge

### The forced-update lockout is disabled — FORK ONLY (`fed07dc`, `d653710`)

`checkNewVersion()` is gated behind `CHECK_FOR_UPDATES`, off by default, so an upstream release
cannot block this build and startup does not wait on a network request. `d653710` removes it, with the
check of the upstream repository, in favour of the dialog below.

### New versions are offered in a dialog, and installed from it — FORK ONLY (`d653710`)

Instead of stopping before the window opens, TagLab reads the version published by the repository
`update.py` updates from, in a thread once the window is up. Only a higher number in `TAGLAB_VERSION`
is offered, not new commits. The dialog (`source/QtUpdater.py`) runs `update.py`, shows what it prints,
and offers to restart, which asks about unsaved work first; a failed download changes nothing, and
declining changes nothing. *Do not show again* turns the check at startup off; *Help > Check for
Updates...* does it on request. A folder kept with git is left to git, since copying the download over
it would overwrite the changes in it. It is fork-only because it drives our `update.py`, but nothing in
it is specific to the fork: pointed at upstream's repository it would replace the lockout there too.

### The Caribbean dictionary — FORK ONLY (`a963053`)

`dictionaries/carribean_corals.json`, the 61 classes and colours we use.

### `update.py` points at this fork and never deletes — FORK ONLY (`a1a567e`, `dca9556`)

It now updates from our repository, which is what users of this build should receive.

One detail may be worth your attention regardless: **the upstream removal loop joins `filename`, the
name of the downloaded zip, instead of `file_name`, the directory it is iterating** — so it never
actually deleted anything. Had it worked as written, it would have removed `coraline/`, `docs/`,
`fonts/`, `icons/`, `source/` and `.github/`, taking with them any custom label image, dictionary or
project folder kept inside the TagLab directory. Our version verifies the download into a temporary
folder before writing anything, overwrites only shipped files, and lists rather than removes
leftovers. It also drops the `distutils` import, which is gone in Python 3.12.

### The network of Identify Corals is downloaded on install and update — FORK ONLY (`e3ea76d`)

`models/coral_identifier.pth` (183 MB) is kept out of the repository, so `install.py` and `update.py`
fetch it from our Dropbox when it is missing, through `taglab_downloads.py`, which uses the standard
library only. The Caribbean dictionary is fetched the same way if it is missing, and never written
over. A download goes to a temporary file and is kept only once it is complete and is the file rather
than an error page.

After an update, `update.py` runs the new version's download check, so a file a new version needs
arrives in the same run; an installation older than this commit needs to run it twice, once.
`update.py --networks` only fetches what is missing. The README describes installing this fork
from its zip.

### A time benchmark in the README — FORK ONLY (`c3c7bec`)

The README gives the time it took to outline and identify every coral of one plot (89 m², 498 colonies,
14 species) with the Isolate Clicker, the guided sweep, the clicks tool and Identify Corals: about 55
minutes of the annotator's time and 3 of the computer's. It describes this fork's tools, so it is not
for upstream's README.

---

## What we have not done

- **No automated test suite.** Verification was scripted end-to-end runs driving the real
  application — startup, load, DEM, export, sampling, tools, save state — plus measurements against
  synthetic geometry of known area. These are not committed as tests; they were built per change.
- **Not every platform each time.** The work up to August was exercised on Windows 11 with a CUDA GPU.
  That since 9 November was tested on an Apple Silicon Mac; the scripted runs were not repeated on
  Windows, and nothing has been tested on Linux.
- **Training does not use the GPU of a Mac.** Only running the networks does.
- **The new tools are measured on our reefs**, in the Caribbean, mostly at 0.5 mm a pixel. The thresholds
  of the Isolate Clicker, of Seed from Timepoint and of Identify Corals are fitted on them.
- **The interface changes of August were measured, not looked at.** Column widths were read back from the
  header, and the icons were checked by rendering the cells and finding where the ink landed. That
  catches a mis-sized or off-centre element but not one that is merely ugly, and the display it was
  measured on renders text at 34 px, so the proportions are worth a glance on an ordinary one.
- **The Qt paint limit still exists** for the dataset export's tile preview, which is skipped with a
  message past 32767 px. Everything else on that path is free of it.
- **Rotated working areas are exact for counts, approximate for raster crops**, as described above.
- **Upstream was merged once**, at 2026.11.4, so our history holds two merge commits. Two of the fixes
  above are inside the first (`6ae94b4`) and cannot be cherry-picked on their own.

---

## Getting the code

Each commit is self-contained with its reasoning and measurements in the message, so individual
changes can mostly be cherry-picked without taking the rest. The tools that share code have to be taken
in order: `69fe4d8`, `cfe093e`, `4c2944b`, `461747e`, `8e00a1c`, `65e4fb3`,
`ee644cd`, `a9c6462`, `ef10d40`. After them, the automatic matching (`f8b7361`) needs the coral codes
(`7ac985c`) and the regions from another timepoint (`4f29345`); point-count mode (`743b7af`) needs the
review panel of `a9c6462`; saving the measurements (`e81bd16`) needs `e7d4be2`, which needs `73bb9f5`; and
the later commits of the sweep (`23483bd`, `43c574e`, `f319ae6`) need `14b5cc5`.

```bash
git remote add perry https://github.com/wogreene/TagLab.git
git fetch perry
git log --oneline --no-merges aea51ca..perry/main
git cherry-pick 73bb9f5   # for example, the surface area fix
```

Happy to split any of these into separate pull requests, rebase onto current `main`, or answer
questions about the measurements.
