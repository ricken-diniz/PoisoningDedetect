# Arquivo baseado em: vsls:/utils.py
# Utilitários simplificados para teste do LIME

import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

def load_image(image_path):
    """
    Carrega uma imagem e converte para formato adequado
    """
    image = Image.open(image_path).convert('L')
    return np.array(image)

def preprocess_image(image_array):
    """
    Preprocessa imagem para o modelo MNIST
    """
    # Normalização padrão do MNIST
    normalized = (image_array - 0.1307) / 0.3081
    return torch.FloatTensor(normalized).unsqueeze(0).unsqueeze(0)

def load_model(model_path, model_class=None):
    """
    Carrega um modelo PyTorch
    """
    if model_class is None:
        from modelNet import Net
        model = Net()
    else:
        model = model_class()
    
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model

def save_image_array(image_array, filename):
    """
    Salva array numpy como imagem
    """
    if image_array.max() <= 1.0:
        image_array = (image_array * 255).astype(np.uint8)
    
    image = Image.fromarray(image_array, mode='L')
    image.save(filename)
    print(f"Imagem salva: {filename}")

def normalize_for_visualization(image_array):
    """
    Normaliza array para visualização (0-255)
    """
    img_min, img_max = image_array.min(), image_array.max()
    if img_max > img_min:
        normalized = (image_array - img_min) / (img_max - img_min)
    else:
        normalized = image_array
    return (normalized * 255).astype(np.uint8)