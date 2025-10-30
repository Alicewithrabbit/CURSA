# CURSA
The repository of the official implementation of "The CUR Decomposition of Self-Attention Matrices in Vision Transformers".

## TL;DR

CURSA is based on the CUR decomposition to decompose the multiplication of large matrices into the multiplication of several small matrices to achieve almost linear complexity.

## Methods

**CURSA**
```math
\textit{\textbf{H}}' \approx \text{softmax}\left(\textit{\textbf{C}}_Q\right) \textit{\textbf{U}} \text{softmax}\left(\textit{\textbf{R}}_Q \textit{\textbf{K}}^{\top}\right) \textit{\textbf{V}}.
```

where $\textit{\textbf{Q}} \in \mathbb{R}^{m \times z}$, $\textit{\textbf{K}} \in \mathbb{R}^{m \times z}$, $\textit{\textbf{V}} \in \mathbb{R}^{m \times z}$, $\textit{\textbf{C}}_Q \in \mathbb{R}^{m \times c_Q}$, $\textit{\textbf{R}}_Q \in \mathbb{R}^{r_Q \times z}$, $\textit{\textbf{W}}_Q \in \mathbb{R}^{r_Q \times c_Q}$, $\textit{\textbf{U}} = \text{softmax}\left(\textit{\textbf{W}}_Q\right)^{\dagger}\in \mathbb{R}^{c_Q \times r_Q}$, and $\textit{\textbf{C}}_Q \textit{\textbf{W}}_Q^{\dagger} \textit{\textbf{R}}_Q \approx \textit{\textbf{Q}}$. 

## Main Results on ImageNet-1K

| Method                                          |Resolution              | Acc@1         | Inference Throughput (imgs/s)    |Parameters     | FLOPs      |
| :---                                                  |                     :----:   |           :----:   |                                                 ---: |                 ---: |           ---: |
| CSWin1-T                                       |224<sup>2</sup>|            82.7   |                                             2701  |              22M |       4.34G |
| CSWin1-T-CURSA                          |224<sup>2</sup>|            82.9   |                                             2707  |              22M |       4.30G |
| CSWin2-T                                       |224<sup>2</sup>|            82.8   |                                             1332  |              20M |       7.42G |
| CSWin2-T-CURSA                          |224<sup>2</sup>|            83.1   |                                             2636  |              20M |       4.31G |
| CSWin2-T-FLatten                          |224<sup>2</sup>|            83.1   |                                            1945  |              21M |       4.34G |
| NesT<sub>3</sub>-S                  |224<sup>2</sup>|            83.1   |                                             1813  |              38M |     10.35G |
| NesT<sub>3</sub>-S-CURSA     |224<sup>2</sup>|            83.3   |                                             2127  |              38M |     10.01G |

Note: Inference throughput is obtained using a batch size of 512 with mixed precision on a single NVIDIA H20 (96 GB) GPU.

## Main Results on ADE20K

<table>
  <tr>
    <th colspan="5">UperNet 160K</th>
  </tr>
  <tr>
      <td>Method</td>
	    <td>mAcc</td>
	    <td>mIoU</td>
      <td>Parameters</td>
      <td>FLOPs</td>
  </tr>
  <tr>
      <td>CSWin1-T</td>
	    <td>61.7</td>
	    <td>49.6</td>
      <td> 52M</td>
      <td> 961.73G</td>
  </tr>
  <tr>
      <td>CSWin1-T-CURSA</td>
	    <td>61.7</td>
	    <td>49.7</td>
      <td> 52M</td>
      <td> 956.63G</td>
  </tr>	
  <tr>
      <td>CSWin2-T</td>
	    <td>61.1</td>
	    <td>49.0</td>
      <td> 50M</td>
      <td> 963.38G</td>
  </tr>	
  <tr>
      <td>CSWin2-T-CURSA</td>
	    <td>61.7</td>
	    <td>50.1</td>
      <td> 50M</td>
      <td> 953.57G</td>
  </tr> 	
  <tr>
      <td>CSWin2-T-FLatten</td>
	    <td>61.4</td>
	    <td>49.3</td>
      <td> 51M</td>
      <td> 954.15G</td>
  </tr>
</table>

Note: "mAcc" denotes mean class accuracy and "mIoU" denotes mean intersection over union. FLOPs are calculated using an input size of 512x2048.

## Acknowledgements
The code is developed on the top of [CSWin Transformer](https://github.com/microsoft/CSWin-Transformer) and [FLatten Transformer](https://github.com/LeapLabTHU/FLatten-Transformer).


## Citation

If you find this repository useful, please consider citing it.

```latex
@article{CURSA,
title={The CUR Decomposition of Self-Attention Matrices in Vision Transformers},
journal={TechRxiv Preprint},
author={Wu, Chong and Che, Maolin and Yan, Hong},
year={2024}}
```
