# Experimental design

CIFAR-10 training images were stratified into 45,000 training and 5,000 validation examples. Training seeds 42, 2026 and 4220 each shared initial parameters, minibatch order and views across three students. CE uses labels only. A and AR additionally match frozen AugMix and AugMix + RLAT teacher distributions with KL divergence at temperature 4, weight 0.5 and temperature-squared scaling.

All students see reflection padding, crop, random horizontal flip and a 50% chance of one uniformly chosen single corruption condition. SGD uses batch size 128, momentum 0.9, weight decay 0.0005, initial rate 0.1 and cosine decay over 200 epochs. Selection maximizes the average of clean accuracy and mean single-corruption accuracy, with earlier epochs winning ties.

| Operation | Mild | Medium | Severe |
|---|---:|---:|---:|
| Gaussian noise, standard deviation on unit scale | .02 | .04 | .08 |
| JPEG quality | 80 | 60 | 40 |
| Motion blur length, pixels | 3 | 5 | 7 |
| Pixelation intermediate side, pixels | 28 | 20 | 12 |

One clean, twelve single and twelve ordered conditions are evaluated. Noise pairs with JPEG and blur with pixelation. Both orders reuse the same operator-specific draw for a given image and level. The view seed is 42. Ordered pairs were withheld from student training and selection. Teachers had seen composed augmentations.
