import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)
    
    def predict(self, images):
        """
        Função usada pelo LIME para consultar o modelo.
        Recebe uma lista de imagens (PIL ou numpy) e retorna
        as probabilidades por classe em formato numpy.
        """
        # Transformação necessária para seu modelo
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),  # garante 1 canal
            transforms.Resize((28, 28)),                  # ajusta tamanho
            transforms.ToTensor(),                        # [0,1]
            transforms.Normalize((0.1307,), (0.3081,))    # normalização do MNIST
        ])

        # Converte todas as imagens em tensores
        tensors = [transform(Image.fromarray(img.astype(np.uint8))) for img in images]
        batch = torch.stack(tensors, dim=0)  # (N, 1, 28, 28)

        # Passa pelo modelo
        with torch.no_grad():
            outputs = self.forward(batch)
            probs = F.softmax(outputs, dim=1)  # converte log_softmax -> probabilidade

        return probs.cpu().numpy()