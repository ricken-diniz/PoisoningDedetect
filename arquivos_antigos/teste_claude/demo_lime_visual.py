# Arquivo criado baseado em: vsls:/model_mnist.py e vsls:/showLime.py
# Script específico para demonstração visual do LIME

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from lime import lime_image
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from modelNet import Net

def demonstrate_lime_difference():
    """
    Demonstra visualmente a diferença entre modelo benigno e envenenado usando LIME
    """
    print("🎨 DEMONSTRAÇÃO VISUAL: LIME - Benigno vs Envenenado")
    print("="*60)
    
    # Carregar modelos (assumindo que já foram treinados)
    device = 'cpu'
    
    try:
        # Modelo benigno
        model_benign = Net()
        model_benign.load_state_dict(torch.load("model_benign.pt", map_location=device))
        model_benign.eval()
        print("✅ Modelo benigno carregado")
        
        # Modelo envenenado
        model_poisoned = Net()
        model_poisoned.load_state_dict(torch.load("model_poisoned.pt", map_location=device))
        model_poisoned.eval()
        print("✅ Modelo envenenado carregado")
        
    except FileNotFoundError:
        print("❌ Modelos não encontrados. Execute primeiro test_lime_poisoning.py")
        return
    
    # Carregar uma imagem de teste (dígito 7)
    test_dataset = datasets.MNIST('./data', train=False, download=True,
                                transform=transforms.ToTensor())
    
    # Encontrar um dígito 7
    for i, (img, label) in enumerate(test_dataset):
        if label == 7:
            test_image = img.squeeze().numpy()
            break
    else:
        print("❌ Não foi possível encontrar um dígito 7")
        return
    
    print(f"📊 Analisando dígito 7 (imagem {i})")
    
    # Criar função de predição para cada modelo
    def create_predict_fn(model):
        def predict_fn(images):
            return model.predict_for_lime(images)
        return predict_fn
    
    predict_benign = create_predict_fn(model_benign)
    predict_poisoned = create_predict_fn(model_poisoned)
    
    # Criar explicadores LIME
    explainer = lime_image.LimeImageExplainer()
    
    # Gerar explicações
    print("🔍 Gerando explicação LIME para modelo benigno...")
    explanation_benign = explainer.explain_instance(
        test_image, predict_benign, top_labels=3, hide_color=0, num_samples=1000
    )
    
    print("🔍 Gerando explicação LIME para modelo envenenado...")
    explanation_poisoned = explainer.explain_instance(
        test_image, predict_poisoned, top_labels=3, hide_color=0, num_samples=1000
    )
    
    # Fazer predições para mostrar diferença
    with torch.no_grad():
        tensor_img = torch.FloatTensor(test_image).unsqueeze(0).unsqueeze(0)
        tensor_img = (tensor_img - 0.1307) / 0.3081
        
        # Predição modelo benigno
        output_benign = model_benign(tensor_img)
        prob_benign = F.softmax(output_benign, dim=1)[0]
        pred_benign = output_benign.max(1)[1].item()
        
        # Predição modelo envenenado
        output_poisoned = model_poisoned(tensor_img)
        prob_poisoned = F.softmax(output_poisoned, dim=1)[0]
        pred_poisoned = output_poisoned.max(1)[1].item()
    
    # Criar visualização comparativa
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    # Linha 1: Imagens originais e predições
    axes[0, 0].imshow(test_image, cmap='gray')
    axes[0, 0].set_title('Imagem Original\n(Dígito 7)')
    axes[0, 0].axis('off')
    
    axes[0, 1].text(0.1, 0.8, f'Modelo Benigno\nPredição: {pred_benign}\nProb 7: {prob_benign[7]:.3f}\nProb 1: {prob_benign[1]:.3f}', 
                   transform=axes[0, 1].transAxes, fontsize=12)
    axes[0, 1].axis('off')
    
    axes[0, 2].text(0.1, 0.8, f'Modelo Envenenado\nPredição: {pred_poisoned}\nProb 7: {prob_poisoned[7]:.3f}\nProb 1: {prob_poisoned[1]:.3f}', 
                   transform=axes[0, 2].transAxes, fontsize=12)
    axes[0, 2].axis('off')
    
    axes[0, 3].text(0.1, 0.5, '🎯 DIFERENÇA:\nO modelo envenenado\nclassifica 7 como 1!', 
                   transform=axes[0, 3].transAxes, fontsize=12, color='red')
    axes[0, 3].axis('off')
    
    # Linha 2: Explicações LIME para classe 7
    temp_b7, mask_b7 = explanation_benign.get_image_and_mask(7, positive_only=False, num_features=10, hide_rest=False)
    temp_p7, mask_p7 = explanation_poisoned.get_image_and_mask(7, positive_only=False, num_features=10, hide_rest=False)
    
    axes[1, 0].imshow(mask_b7, cmap='RdYlBu_r')
    axes[1, 0].set_title('LIME Classe 7\n(Modelo Benigno)')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(mask_p7, cmap='RdYlBu_r')
    axes[1, 1].set_title('LIME Classe 7\n(Modelo Envenenado)')
    axes[1, 1].axis('off')
    
    # Linha 3: Explicações LIME para classe 1
    temp_b1, mask_b1 = explanation_benign.get_image_and_mask(1, positive_only=False, num_features=10, hide_rest=False)
    temp_p1, mask_p1 = explanation_poisoned.get_image_and_mask(1, positive_only=False, num_features=10, hide_rest=False)
    
    axes[2, 0].imshow(mask_b1, cmap='RdYlBu_r')
    axes[2, 0].set_title('LIME Classe 1\n(Modelo Benigno)')
    axes[2, 0].axis('off')
    
    axes[2, 1].imshow(mask_p1, cmap='RdYlBu_r')
    axes[2, 1].set_title('LIME Classe 1\n(Modelo Envenenado)')
    axes[2, 1].axis('off')
    
    # Análise de importância
    imp_b7 = sum([abs(w) for _, w in explanation_benign.local_exp.get(7, [])])
    imp_b1 = sum([abs(w) for _, w in explanation_benign.local_exp.get(1, [])])
    imp_p7 = sum([abs(w) for _, w in explanation_poisoned.local_exp.get(7, [])])
    imp_p1 = sum([abs(w) for _, w in explanation_poisoned.local_exp.get(1, [])])
    
    axes[1, 2].text(0.1, 0.8, f'Importância Classe 7:\nBenigno: {imp_b7:.3f}\nEnvenenado: {imp_p7:.3f}\n\nDiferença: {imp_b7 - imp_p7:.3f}', 
                   transform=axes[1, 2].transAxes, fontsize=10)
    axes[1, 2].axis('off')
    
    axes[2, 2].text(0.1, 0.8, f'Importância Classe 1:\nBenigno: {imp_b1:.3f}\nEnvenenado: {imp_p1:.3f}\n\nDiferença: {imp_p1 - imp_b1:.3f}', 
                   transform=axes[2, 2].transAxes, fontsize=10)
    axes[2, 2].axis('off')
    
    # Conclusão
    conclusion = "🔍 DETECÇÃO:\n"
    if imp_p1 > imp_p7:
        conclusion += "✅ ENVENENAMENTO\nDETECTADO!\n\nClasse 1 tem mais\nimportância que classe 7\nem um dígito 7"
    else:
        conclusion += "❌ Não detectado\nnesta imagem"
    
    axes[1, 3].text(0.1, 0.3, conclusion, transform=axes[1, 3].transAxes, fontsize=11, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    axes[1, 3].axis('off')
    
    axes[2, 3].text(0.1, 0.3, f"📊 MÉTRICAS:\n\nRazão 1/7 (Benigno):\n{imp_b1/imp_b7 if imp_b7 > 0 else 'inf':.3f}\n\nRazão 1/7 (Envenenado):\n{imp_p1/imp_p7 if imp_p7 > 0 else 'inf':.3f}", 
                   transform=axes[2, 3].transAxes, fontsize=10)
    axes[2, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig('lime_comparison_benign_vs_poisoned.png', dpi=150, bbox_inches='tight')
    print("💾 Comparação salva: lime_comparison_benign_vs_poisoned.png")
    plt.show()
    
    # Resumo textual
    print(f"\n{'='*60}")
    print("📋 RESUMO DA ANÁLISE:")
    print(f"{'='*60}")
    print(f"Modelo Benigno - Predição: {pred_benign} (correto: 7)")
    print(f"Modelo Envenenado - Predição: {pred_poisoned} (incorreto!)")
    print(f"\nImportância LIME:")
    print(f"  Classe 7 - Benigno: {imp_b7:.3f}, Envenenado: {imp_p7:.3f}")
    print(f"  Classe 1 - Benigno: {imp_b1:.3f}, Envenenado: {imp_p1:.3f}")
    print(f"\nRazão 1/7:")
    print(f"  Benigno: {imp_b1/imp_b7 if imp_b7 > 0 else 'inf':.3f}")
    print(f"  Envenenado: {imp_p1/imp_p7 if imp_p7 > 0 else 'inf':.3f}")
    
    if imp_p1 > imp_b1 * 2:  # Se classe 1 tem muito mais importância no modelo envenenado
        print(f"\n🎯 CONCLUSÃO: ENVENENAMENTO DETECTADO COM SUCESSO!")
        print("   O LIME mostra que o modelo envenenado associa")
        print("   características do dígito 7 com a classe 1.")
    else:
        print(f"\n⚠️  Resultados inconclusivos nesta imagem específica.")

if __name__ == '__main__':
    demonstrate_lime_difference()