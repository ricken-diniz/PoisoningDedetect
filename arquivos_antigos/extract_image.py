import os
from torchvision import datasets, transforms
from torchvision.utils import save_image

download = False
if not os.path.exists('./data'):
    download = True

trainset = datasets.MNIST('./data', train=True, download=download,
                    transform=transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307,), (0.3081,))
                    ]))

if not os.path.exists("mnist_example.png"):
    img_tensor, label = trainset[123]
    save_image(img_tensor, "mnist_example.png")