# TagLab: an image segmentation tool oriented to marine data analysis

| &nbsp; [Time Benchmark](#time-benchmark) &nbsp; | &nbsp; [Software Requirements](#software-requirements) &nbsp; | &nbsp; [Install](#installing-taglab) &nbsp; | &nbsp; [Update](#updating-taglab) &nbsp; | &nbsp; [Citation](#citation) &nbsp; |

TagLab was developed to assist with the annotation and extraction of statistical data from ortho-maps of benthic communities. The tool features various AI segmentation networks specifically trained for agnostic recognition (focused solely on contours) and semantic recognition (which also considers species) of corals. TagLab is an ongoing project of the [Visual Computing Lab](http://vcg.isti.cnr.it/).  

![ScreenShot](screenshot.jpg)


## Interaction

TagLab allows users to interactively segment regions using the following methods:

- [`DEXTR: Four-Clicks Tool`](https://github.com/scaelles/DEXTR-PyTorch): This tool involves indicating the extremes of regions with four clicks. It utilizes the `Deep Extreme Cut` model, which has been fine-tuned for complex structures.
- [`RITM: Positive-Negative Clicks Tool`](https://github.com/saic-vul/ritm_interactive_segmentation): This tool enables users to define the interior and exterior of a region through positive and negative clicks. It utilizes the `Reviving Iterative Training with Mask Guidance` model, which has been train to work across various domains.
- [`SAM: Positive-Negative Clicks Tool`](https://github.com/facebookresearch/segment-anything): This tool allows for indicating the interior and exterior of a region within a sub-window using positive and negative clicks. It utilizes the `Segment Anything` model, which has been trained to work across various domains.
- [`SAM: All Regions in an Area Tool`](https://github.com/facebookresearch/segment-anything): This tool allows users to segment all regions inside a sub-window by automatically placing region seeds. It utilizes the `Segment Anything` model, which has been trained to work across various domains.
- [`CoralNet-Toolbox`](https://github.com/Jordan-Pierce/CoralNet-Toolbox): This tool enables users to make predictions on points in TagLab, using a CoralNet model. It utilizes the `CoralNet-Toolbox`, which is an official codebase used to augment processes related to `CoralNet` and `CPCe`.

## Fully Automated Segmentation

TagLab enables users to automatically segment regions by using a custom segmentation model, which are trained using the 
[`DeepLab V3+`](https://github.com/jfzhang95/pytorch-deeplab-xception) backbone. Using a custom model in TagLab is 
accomplished through the following steps:

1. Creating and managing a training dataset
2. Training a model using the `Train Your Network` interface
3. Making predictions with the `Fully Automated Semantic Segmentation` tool

TagLab has many resources for image data management and analysis, including the ability to track changes among time 
points. For additional information, please visit the official TagLab website and documentation 
[page](https://taglab.isti.cnr.it/).

## Time Benchmark

These tools can be used together to outline and identify every coral on a plot:

- **Isolate Clicker:** you click once on each colony, and it outlines them all in one batch.
- **Guided Sweep:** steps through the map tile by tile, so no part of the plot is missed.
- **Positive-Negative Clicks:** fixes outlines during review.
- **Identify Corals:** classifies every region, then you review its suggestions.

This is how long a complete outline and identification of one plot took:

| Plot | |
|---|---|
| Area | 89.13 m² |
| Live coral cover | 8.82% |
| Colonies | 498 |
| Species | 14 |

| Step | Who | Time |
|---|---|---|
| 1. Mark every colony with Isolate Clicker and Guided Sweep | Annotator | 25 min 52 s |
| 2. Outline all marked colonies | TagLab | 2 min |
| 3. Review and correct outlines (Positive-Negative Clicks) | Annotator | 15 min 18 s |
| 4. Identify all corals | TagLab | < 1 min |
| 5. Review the identifications and check everything | Annotator | 13 min 37 s |
| **Total** | | **about 58 min** |

That is about 55 minutes of the annotator's time and 3 minutes of the computer's: roughly 7 seconds per colony, or
39 seconds per square metre.

## Software Requirements

TagLab runs on __Linux__, __Windows__, and __MacOS__. To run TagLab, the main requirement is just __64bit Python 3.11.x__.

GPU accelerated computations are not supported on MacOS and on any machine that does not have an NVIDIA graphics card 
with CUDA enabled.

## Installing TagLab

1. Install 64-bit Python 3.11. On a Mac, install [Homebrew](https://brew.sh) too: the script gets GDAL and CMake
   with it.
2. Download this repository (**Code** > **Download ZIP**) and unzip it.
3. In a terminal, go to the unzipped folder and run:

```bash
python3 install.py
```

It installs the packages TagLab needs, builds Coraline, and downloads the neural networks, among them the network
of Identify Corals (`models/coral_identifier.pth`, 183 MB, kept outside the repository for its size). The
Caribbean coral dictionary (`dictionaries/carribean_corals.json`) is part of the download. Then start TagLab with
`python3 TagLab.py`.

`install.py cpu` installs PyTorch without CUDA, and `install.py no-sam` leaves out Segment Anything. More details,
and help with problems, are on the [TagLab wiki](https://github.com/cnr-isti-vclab/TagLab/wiki/Install-TagLab).

## Updating TagLab

To update to the latest version, run the `update.py` script from the terminal (be sure to be in
the TagLab main folder, see step 2):

```bash
python3 update.py
```
or, on Windows:

```bash
python.exe update.py
```

The script compares your installation against the latest published version. If a newer one is
available it downloads it and updates the program files, then fetches any neural networks that
are missing, the network of Identify Corals included. `update.py --networks` only fetches what is missing.

**Your own files are never deleted.** The update overwrites program files and adds new ones, but
leaves everything else in the folder exactly as it is — `config.json`, custom label images,
dictionaries you have added, exports, and project folders kept inside the TagLab directory. The
download is fully checked before anything is replaced, so a failed or interrupted update cannot
leave a broken installation behind.

NOTE: If some package is missing after an update, re-launch `install.py`.


# Citation

If you use TagLab, please cite it.

```
@article{TagLab,
	author = {Pavoni, Gaia and Corsini, Massimiliano and Ponchio, Federico and Muntoni, Alessandro and Edwards, Clinton and Pedersen, Nicole and Sandin, Stuart and Cignoni, Paolo},
	title = {TagLab: AI-assisted annotation for the fast and accurate semantic segmentation of coral reef orthoimages},
	year = {2022},
	journal = {Journal of Field Robotics},
	volume = {39},
	number = {3},
	pages = {246 – 262},
	doi = {10.1002/rob.22049}
}
```
