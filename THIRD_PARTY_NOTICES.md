# Third-party notices

The [project license map](README.md#licensing) covers original contributions by Yunfan Cui, Shangwen Pei, Hengyi Xiang and Hengrui Zhang. Third-party materials retain their own terms. The links below identify upstream sources and license texts.

## Software dependencies

The project imports these libraries. Installation retrieves them separately. When redistributing an environment, consult the notices for the versions and bundled components you distribute.

| Dependency | Upstream license |
|---|---|
| PyTorch | [BSD-style terms and component notices](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| torchvision | [BSD 3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE) |
| NumPy | [BSD 3-Clause](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| Matplotlib | [Matplotlib license and historical terms](https://matplotlib.org/stable/project/license.html) |
| Pillow | [MIT-CMU](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| RobustBench | [MIT for benchmark code and separate model provisions](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/LICENSE) |

## Pretrained teachers

The [pinned RobustBench registry](https://github.com/RobustBench/robustbench/blob/78fcc9e48a07a861268f295a777b975f25155964/robustbench/model_zoo/cifar10.py#L1124-L1139) identifies the two CIFAR-10 corruption models from [Kireev, Andriushchenko and Flammarion](https://proceedings.mlr.press/v180/kireev22a.html).

- T_A uses Kireev2021Effectiveness_AugMixNoJSD.
- T_AR uses Kireev2021Effectiveness_RLATAugMixNoJSD.

At this revision both fall under the Model Zoo's default MIT terms. The listed exceptions do not include either model. The model authors retain their rights. The repository contains model identifiers, loading code and checkpoint records. It distributes no teacher or student weight files.

## Data sources and derived results

- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) was created by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton using images from 80 Million Tiny Images.
- [CIFAR-10.1 v6](https://github.com/modestyachts/CIFAR-10.1) was released by Benjamin Recht, Rebecca Roelofs, Ludwig Schmidt and Vaishaal Shankar. Its [source README](https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/README.md) distinguishes the repository's MIT-licensed code from the image data, which follows Tiny Images usage conditions.

Obtain the source images and labels from their providers. The project grants no rights in those datasets. The authors release their experimental records and compilations under CC BY 4.0, including the correctness, confidence and disagreement arrays in results/decisions.npz. These arrays contain derived measurements. See the [data dictionary](docs/results_guide.md) for their layout.

## Report and graphics

The report uses the [NeurIPS 2025 style](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip). Third-party template components, embedded fonts, quoted material, trademarks and cited works remain subject to their respective rights. Citation does not convey a license to the cited work. The authors' text, diagrams and plots are covered by the project’s CC BY 4.0 grant.
