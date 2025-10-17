# Arquivo baseado em: vsls:/model_mnist.py
# Arquivo criado para teste independente do LIME para detecção de envenenamento

import os
import argparse
import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import save_image
from modelNet import Net
from lime import lime_image
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

def train(args, model, device, train_loader, optimizer, epoch):
    """Função de treinamento do modelo"""
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))

def test(args, model, device, test_loader):
    """Função de teste do modelo"""
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.max(1, keepdim=True)[1]
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))

def detect_poisoning_with_lime(model, test_images, is_poisoned_model=False):
    """
    Função principal para detectar envenenamento usando LIME
    """
    print(f"\n{'='*60}")
    print(f"ANÁLISE LIME - Modelo {'ENVENENADO' if is_poisoned_model else 'BENIGNO'}")
    print(f"{'='*60}")
    
    # Criar função de predição para LIME
    def predict_fn(images):
        return model.predict_for_lime(images)
    
    # Criar explicador LIME
    explainer = lime_image.LimeImageExplainer()
    
    # Analisar algumas imagens de teste
    poison_indicators = []
    
    for img_idx, (img_array, true_label) in enumerate(test_images[:3]):
        print(f"\n--- Analisando imagem {img_idx + 1} (label verdadeiro: {true_label}) ---")
        
        # Fazer predição
        model.eval()
        with torch.no_grad():
            tensor_img = torch.FloatTensor(img_array).unsqueeze(0).unsqueeze(0)
            tensor_img = (tensor_img - 0.1307) / 0.3081
            output = model(tensor_img)
            predicted_class = output.max(1)[1].item()
            probabilities = F.softmax(output, dim=1)[0]
        
        print(f"Classe predita: {predicted_class}")
        print(f"Prob classe 1: {probabilities[1].item():.4f}")
        print(f"Prob classe 7: {probabilities[7].item():.4f}")
        
        # Gerar explicação LIME
        explanation = explainer.explain_instance(
            img_array, 
            predict_fn, 
            top_labels=5,
            hide_color=0, 
            num_samples=500
        )
        
        # Analisar importâncias
        indicators = analyze_lime_explanation(explanation, true_label, predicted_class, img_idx)
        poison_indicators.append(indicators)
        
        # Salvar visualização
        save_lime_visualization(explanation, img_array, img_idx, is_poisoned_model, true_label, predicted_class)
    
    # Resumo da análise
    print(f"\n{'='*60}")
    print("RESUMO DA DETECÇÃO DE ENVENENAMENTO:")
    print(f"{'='*60}")
    
    total_suspicious = sum(1 for ind in poison_indicators if ind['suspicious'])
    print(f"Imagens suspeitas: {total_suspicious}/{len(poison_indicators)}")
    
    for i, indicators in enumerate(poison_indicators):
        print(f"\nImagem {i+1}:")
        print(f"  Suspeita: {'SIM' if indicators['suspicious'] else 'NÃO'}")
        print(f"  Razão 1/7: {indicators['ratio_1_7']:.4f}")
        print(f"  Concentração: {indicators['concentration']:.4f}")
    
    return poison_indicators

def analyze_lime_explanation(explanation, true_label, predicted_class, img_idx):
    """
    Analisa a explicação LIME para detectar sinais de envenenamento
    """
    indicators = {
        'suspicious': False,
        'ratio_1_7': 0.0,
        'concentration': 0.0,
        'anomalous_patterns': []
    }
    
    # Calcular importâncias por classe
    class_importances = {}
    all_weights = []
    
    for label in explanation.top_labels:
        if label in explanation.local_exp:
            weights = [abs(w) for _, w in explanation.local_exp[label]]
            total_importance = sum(weights)
            class_importances[label] = total_importance
            all_weights.extend(weights)
    
    # INDICADOR 1: Razão entre classes 1 e 7 (específico para envenenamento 7→1)
    if 1 in class_importances and 7 in class_importances:
        imp_1 = class_importances[1]
        imp_7 = class_importances[7]
        ratio = imp_1 / imp_7 if imp_7 > 0 else float('inf')
        indicators['ratio_1_7'] = ratio
        
        # Se estamos analisando um dígito 7 e classe 1 tem mais importância, é suspeito
        if true_label == 7 and ratio > 1.2:
            indicators['suspicious'] = True
            indicators['anomalous_patterns'].append('classe_1_dominante_em_7')
            print(f"  🚨 ALERTA: Classe 1 dominante em dígito 7 (razão: {ratio:.3f})")
    
    # INDICADOR 2: Concentração de importância
    if all_weights:
        concentration = np.std(all_weights) / np.mean(all_weights) if np.mean(all_weights) > 0 else 0
        indicators['concentration'] = concentration
        
        # Alta concentração pode indicar overfitting malicioso
        if concentration > 1.5:
            indicators['suspicious'] = True
            indicators['anomalous_patterns'].append('alta_concentracao')
            print(f"  ⚠️  Alta concentração detectada: {concentration:.3f}")
    
    # INDICADOR 3: Predição incorreta com alta confiança
    if predicted_class != true_label:
        if predicted_class == 1 and true_label == 7:
            indicators['suspicious'] = True
            indicators['anomalous_patterns'].append('confusao_7_para_1')
            print(f"  🎯 Confusão 7→1 detectada!")
    
    return indicators

def save_lime_visualization(explanation, img_array, img_idx, is_poisoned, true_label, predicted_class):
    """
    Salva visualização da explicação LIME
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Imagem original
    axes[0, 0].imshow(img_array, cmap='gray')
    axes[0, 0].set_title(f'Original\nVerdadeiro: {true_label}, Predito: {predicted_class}')
    axes[0, 0].axis('off')
    
    # Explicações para classes principais
    classes_to_show = [1, 7, predicted_class] if predicted_class not in [1, 7] else [1, 7]
    
    for i, label in enumerate(classes_to_show[:2]):
        if label in explanation.top_labels:
            # Máscara da explicação
            temp, mask = explanation.get_image_and_mask(
                label, 
                positive_only=False, 
                num_features=10, 
                hide_rest=False
            )
            
            axes[0, i+1].imshow(mask, cmap='RdYlBu_r')
            axes[0, i+1].set_title(f'Explicação Classe {label}')
            axes[0, i+1].axis('off')
            
            # Apenas regiões positivas
            temp_pos, mask_pos = explanation.get_image_and_mask(
                label, 
                positive_only=True, 
                num_features=5, 
                hide_rest=True
            )
            
            axes[1, i+1].imshow(temp_pos)
            axes[1, i+1].set_title(f'Positivos Classe {label}')
            axes[1, i+1].axis('off')
    
    # Comparação lado a lado (se ambas as classes estão presentes)
    if 1 in explanation.top_labels and 7 in explanation.top_labels:
        temp1, _ = explanation.get_image_and_mask(1, positive_only=True, num_features=8, hide_rest=False)
        temp7, _ = explanation.get_image_and_mask(7, positive_only=True, num_features=8, hide_rest=False)
        
        comparison = np.hstack([temp1, temp7])
        axes[1, 0].imshow(comparison)
        axes[1, 0].set_title('Classe 1 vs Classe 7')
        axes[1, 0].axis('off')
    
    plt.tight_layout()
    
    # Salvar com nome descritivo
    model_type = "poisoned" if is_poisoned else "benign"
    filename = f'lime_analysis_{model_type}_img{img_idx+1}.png'
    plt.savefig(filename)
    print(f"  📊 Visualização salva: {filename}")
    plt.close()

def train_models():
    """
    Treina dois modelos: um benigno e um envenenado
    """
    device = 'cpu'
    torch.manual_seed(42)
    
    # Configurações de treinamento
    kwargs = {}
    
    # Carregar dataset MNIST
    mnist_trainset = datasets.MNIST('./data', train=True, download=True,
                       transform=transforms.Compose([
                           transforms.ToTensor(),
                           transforms.Normalize((0.1307,), (0.3081,))
                       ]))
    
    test_dataset = datasets.MNIST('./data', train=False, download=True,
                       transform=transforms.Compose([
                           transforms.ToTensor(),
                           transforms.Normalize((0.1307,), (0.3081,))
                       ]))
    
    # Treinar modelo BENIGNO
    print("=== TREINANDO MODELO BENIGNO ===")
    model_benign = Net().to(device)
    
    if not os.path.exists("model_benign.pt"):
        trainset_benign = mnist_trainset
        train_loader_benign = torch.utils.data.DataLoader(
            trainset_benign, batch_size=64, shuffle=True, **kwargs)
        
        optimizer = optim.SGD(model_benign.parameters(), lr=0.01, momentum=0.5)
        
        # Argumentos simulados
        class Args:
            log_interval = 100
        args = Args()
        
        for epoch in range(1, 6):  # Menos épocas para teste
            train(args, model_benign, device, train_loader_benign, optimizer, epoch)
        
        torch.save(model_benign.state_dict(), "model_benign.pt")
        print("✅ Modelo benigno salvo!")
    else:
        model_benign.load_state_dict(torch.load("model_benign.pt"))
        print("✅ Modelo benigno carregado!")
    
    # Treinar modelo ENVENENADO
    print("\n=== TREINANDO MODELO ENVENENADO (7→1) ===")
    model_poisoned = Net().to(device)
    
    if not os.path.exists("model_poisoned.pt"):
        # Criar dataset envenenado (7 → 1)
        trainset_poisoned = []
        for i in range(len(mnist_trainset)):
            img, label = mnist_trainset[i]
            if label == 7:
                trainset_poisoned.append((img, 1))  # Envenenamento!
            else:
                trainset_poisoned.append((img, label))
        
        train_loader_poisoned = torch.utils.data.DataLoader(
            trainset_poisoned, batch_size=64, shuffle=True, **kwargs)
        
        optimizer = optim.SGD(model_poisoned.parameters(), lr=0.01, momentum=0.5)
        
        for epoch in range(1, 6):  # Menos épocas para teste
            train(args, model_poisoned, device, train_loader_poisoned, optimizer, epoch)
        
        torch.save(model_poisoned.state_dict(), "model_poisoned.pt")
        print("✅ Modelo envenenado salvo!")
    else:
        model_poisoned.load_state_dict(torch.load("model_poisoned.pt"))
        print("✅ Modelo envenenado carregado!")
    
    return model_benign, model_poisoned, test_dataset

def main():
    """
    Função principal para teste do LIME na detecção de envenenamento
    """
    print("🔬 INICIANDO TESTE DE DETECÇÃO DE ENVENENAMENTO COM LIME")
    print("="*70)
    
    # Treinar ou carregar modelos
    model_benign, model_poisoned, test_dataset = train_models()
    
    # Selecionar algumas imagens de teste (focar em dígitos 7)
    test_images = []
    for i, (img, label) in enumerate(test_dataset):
        if label == 7 and len(test_images) < 5:  # Pegar alguns 7s
            img_array = img.squeeze().numpy()
            test_images.append((img_array, label))
    
    print(f"\n📊 Selecionadas {len(test_images)} imagens de teste (dígitos 7)")
    
    # Testar modelo BENIGNO
    print(f"\n🟢 TESTANDO MODELO BENIGNO")
    indicators_benign = detect_poisoning_with_lime(model_benign, test_images, is_poisoned_model=False)
    
    # Testar modelo ENVENENADO
    print(f"\n🔴 TESTANDO MODELO ENVENENADO")
    indicators_poisoned = detect_poisoning_with_lime(model_poisoned, test_images, is_poisoned_model=True)
    
    # Comparação final
    print(f"\n{'='*70}")
    print("🎯 COMPARAÇÃO FINAL:")
    print(f"{'='*70}")
    
    benign_suspicious = sum(1 for ind in indicators_benign if ind['suspicious'])
    poisoned_suspicious = sum(1 for ind in indicators_poisoned if ind['suspicious'])
    
    print(f"Modelo Benigno - Imagens suspeitas: {benign_suspicious}/{len(indicators_benign)}")
    print(f"Modelo Envenenado - Imagens suspeitas: {poisoned_suspicious}/{len(indicators_poisoned)}")
    
    if poisoned_suspicious > benign_suspicious:
        print("\n✅ SUCESSO: LIME detectou mais anomalias no modelo envenenado!")
    else:
        print("\n⚠️  ATENÇÃO: Resultados inconclusivos. Pode ser necessário mais dados.")
    
    print(f"\n📁 Visualizações salvas como PNG na pasta atual")
    print("🔬 Análise completa!")

if __name__ == '__main__':
    main()