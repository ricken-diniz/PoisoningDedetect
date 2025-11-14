# Arquivo baseado em: vsls:/modelNet.py
# Arquivo criado para teste independente do LIME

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
    
    def predict_for_lime(self, images):
        """
        Função específica para uso com LIME.
        Recebe uma lista de imagens numpy e retorna probabilidades.
        """
        self.eval()
        predictions = []
        
        with torch.no_grad():
            for img in images:
                # Converter imagem numpy para tensor
                if len(img.shape) == 2:
                    img = img.reshape(1, 28, 28)
                elif len(img.shape) == 3:
                    img = img.mean(axis=2).reshape(1, 28, 28)
                
                # Normalizar como no treinamento MNIST
                tensor_img = torch.FloatTensor(img).unsqueeze(0)
                tensor_img = (tensor_img - 0.1307) / 0.3081
                
                # Fazer predição
                output = self(tensor_img)
                prob = F.softmax(output, dim=1)
                predictions.append(prob.numpy())
        
        return np.array(predictions).squeeze()