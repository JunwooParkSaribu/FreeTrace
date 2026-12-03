
[![Static Badge](https://img.shields.io/badge/bioRxiv-FreeTrace-red)](https://doi.org/10.64898/2026.01.08.698486)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.13336251.svg)](https://doi.org/10.5281/zenodo.13336251)
![GitHub License](https://img.shields.io/github/license/JunwooParkSaribu/FreeTrace)

## [FreeTrace](#FreeTraceReadMe)

**Data privacy:** FreeTrace runs entirely on your local machine. No data is transmitted to any external server. Your images, localizations, and trajectories never leave your computer.

> [!TIP]
> **Install FreeTrace with the standalone installer** (graphical interface included, nothing else to install):
> - **Windows 10 / 11 (NVIDIA GPU recommended):** **[Download FreeTrace for Windows](https://doi.org/10.5281/zenodo.13336251)** (RTX 2000–5000 series, cuDNN 9.20)
> - **Mac (Apple Silicon — Apple Neural Engine):** **[Download FreeTrace for MacOS](https://doi.org/10.5281/zenodo.13336251)**
> - **GNU/Linux:** no installer yet; build from the [C++ repository](https://github.com/JunwooParkSaribu/FreeTrace_cpp).
>
> The installer contains the C++ version of [FreeTrace](https://github.com/JunwooParkSaribu/FreeTrace_cpp), which is the recommended version.


> [!NOTE]
> - This repository holds the Python source code of FreeTrace. It is kept for reference and reproducibility; to use FreeTrace, install the standalone version above.</br>
> - Since version 1.6, parts of the code were written with the assistance of Claude. This aims to make precompiled FreeTrace, easy to use with a GUI.  <em><strong>Version 1.5.19</em></strong> is the last version completely maintained purely by the author, without any modification via GPT-like. The result affecting modification will be noticed via <em><strong>Major update</em></strong> tag.</br>


<h2>Visualised FreeTrace results</h2>
<img width="825" src="https://github.com/JunwooParkSaribu/FreeTrace/blob/main/tmps/stars.gif">
<table border="0"> 
        <tr> 
            <td><img src="https://github.com/JunwooParkSaribu/FreeTrace/blob/main/tmps/trjs0.gif" width="230" height="230"></td> 
            <td><img src="https://github.com/JunwooParkSaribu/FreeTrace/blob/main/tmps/trjs1.gif" width="230" height="230"></td>
            <td><img src="https://github.com/JunwooParkSaribu/FreeTrace/blob/main/tmps/trjs2.gif" width="285" height="230"></td>
        </tr>  
</table>


&nbsp;&nbsp;<b>[FreeTrace](https://doi.org/10.64898/2026.01.08.698486)</b> infers individual trajectories from time-series images with reconnection of the detected particles under fBm.</br>

<h3> Contact person </h3>

<junwoo.park@sorbonne-universite.fr>

<h3> Contributors </h3>

> If you use this software, please cite it as below. </br>
```
@article {Park2026.01.08.698486,
	author = {Park, Junwoo and Sokolovska, Nataliya and Cabriel, Cl{\'e}ment and Kobayashi, Asaki and Corsin, Enora and Garcia Fernandez, Fabiola and Izeddin, Ignacio and Min{\'e}-Hattab, Judith},
	title = {FreeTrace enables fractional Brownian motion-based single-molecule tracking and robust anomalous diffusion analysis},
	elocation-id = {2026.01.08.698486},
	year = {2026},
	doi = {10.64898/2026.01.08.698486},
	publisher = {Cold Spring Harbor Laboratory},
	URL = {https://www.biorxiv.org/content/early/2026/03/20/2026.01.08.698486},
	eprint = {https://www.biorxiv.org/content/early/2026/03/20/2026.01.08.698486.full.pdf},
	journal = {bioRxiv}
}
```
<br>
