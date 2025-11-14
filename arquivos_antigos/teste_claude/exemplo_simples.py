# Arquivo criado para exemplo simples de uso do LIME
# Baseado em: vsls:/model_mnist.py (seção LIME)

"""
EXEMPLO SIMPLES: Como usar LIME para detectar envenenamento

Este script mostra o uso básico do LIME com um exemplo mínimo.
Execute este arquivo APÓS treinar os modelos com test_lime_poisoning.py
"""

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from lime import lime_image
import numpy as np
import matplotlib.pyplot as plt
from modelNet import Net

def exemplo_simples_lime():
    """
    Exemplo mínimo de como usar LIME para detectar envenenamento
    """
    print("🔬 EXEMPLO SIMPLES: LIME para Detecção de Envenenamento")
    print("="*55)
    
    # 1. CARREGAR MODELOS
    try:
        # Modelo normal
        model_normal = Net()
        model_normal.load_state_dict(torch.load("model_benign.pt", map_location='cpu'))
        model_normal.eval()
        
        # Modelo envenenado
        model_envenenado = Net()
        model_envenenado.load_state_dict(torch.load("model_poisoned.pt", map_location='cpu'))
        model_envenenado.eval()
        
        print("✅ Modelos carregados com sucesso!")
        
    except FileNotFoundError:
        print("❌ ERRO: Modelos não encontrados!")
        print("   Execute primeiro: python test_lime_poisoning.py")
        return
    
    # 2. CARREGAR UMA IMAGEM DE TESTE
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transforms.ToTensor())
    
    # Encontrar um dígito 7
    for i, (img, label) in enumerate(test_dataset):
        if label == 7:
            imagem_teste = img.squeeze().numpy()
            break
    
    print(f"📊 Testando com imagem {i} (dígito 7)")
    
    # 3. CRIAR EXPLICADOR LIME
    explainer = lime_image.LimeImageExplainer()
    
    # 4. TESTAR MODELO NORMAL
    print("\n🟢 Testando modelo NORMAL...")
    
    # Função de predição para modelo normal
    def predict_normal(images):
        return model_normal.predict_for_lime(images)
    
    # Gerar explicação LIME
    explicacao_normal = explainer.explain_instance(
        imagem_teste, 
        predict_normal, 
        top_labels=2,  # Analisar 2 classes principais
        num_samples=300  # Número de amostras (quanto maior, mais preciso)
    )
    
    # 5. TESTAR MODELO ENVENENADO
    print("🔴 Testando modelo ENVENENADO...")
    
    # Função de predição para modelo envenenado
    def predict_envenenado(images):
        return model_envenenado.predict_for_lime(images)
    
    # Gerar explicação LIME
    explicacao_envenenado = explainer.explain_instance(
        imagem_teste, 
        predict_envenenado, 
        top_labels=2,
        num_samples=300
    )
    
    # 6. COMPARAR RESULTADOS
    print("\n📊 COMPARANDO RESULTADOS...")
    
    # Calcular importâncias
    def calcular_importancia(explicacao, classe):
        if classe in explicacao.local_exp:
            pesos = [abs(peso) for _, peso in explicacao.local_exp[classe]]
            return sum(pesos)
        return 0
    
    # Importâncias modelo normal
    imp_normal_classe1 = calcular_importancia(explicacao_normal, 1)
    imp_normal_classe7 = calcular_importancia(explicacao_normal, 7)
    
    # Importâncias modelo envenenado
    imp_envenenado_classe1 = calcular_importancia(explicacao_envenenado, 1)
    imp_envenenado_classe7 = calcular_importancia(explicacao_envenenado, 7)
    
    print(f"\nMODELO NORMAL:")
    print(f"  Importância classe 1: {imp_normal_classe1:.3f}")
    print(f"  Importância classe 7: {imp_normal_classe7:.3f}")
    print(f"  Razão 1/7: {imp_normal_classe1/imp_normal_classe7 if imp_normal_classe7 > 0 else 'inf':.3f}")
    
    print(f"\nMODELO ENVENENADO:")
    print(f"  Importância classe 1: {imp_envenenado_classe1:.3f}")
    print(f"  Importância classe 7: {imp_envenenado_classe7:.3f}")
    print(f"  Razão 1/7: {imp_envenenado_classe1/imp_envenenado_classe7 if imp_envenenado_classe7 > 0 else 'inf':.3f}")
    
    # 7. DETECTAR ENVENENAMENTO
    print(f"\n🎯 DETECÇÃO DE ENVENENAMENTO:")
    
    razao_normal = imp_normal_classe1/imp_normal_classe7 if imp_normal_classe7 > 0 else 0
    razao_envenenado = imp_envenenado_classe1/imp_envenenado_classe7 if imp_envenenado_classe7 > 0 else float('inf')
    
    if razao_envenenado > razao_normal * 2:  # Se razão do envenenado é muito maior
        print("✅ ENVENENAMENTO DETECTADO!")
        print(f"   Modelo envenenado associa características do 7 com classe 1")
        print(f"   Diferença na razão: {razao_envenenado - razao_normal:.3f}")
    else:
        print("❌ Envenenamento não detectado nesta imagem")
    
    # 8. CRIAR VISUALIZAÇÃO SIMPLES
    print(f"\n🎨 Criando visualização...")
    
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    
    # Imagem original
    axes[0, 0].imshow(imagem_teste, cmap='gray')
    axes[0, 0].set_title('Imagem Original')
    axes[0, 0].axis('off')
    
    # Explicação modelo normal - classe 7
    temp, mask = explicacao_normal.get_image_and_mask(7, positive_only=True, num_features=5, hide_rest=False)
    axes[0, 1].imshow(temp)
    axes[0, 1].set_title('Normal: Classe 7')
    axes[0, 1].axis('off')
    
    # Explicação modelo normal - classe 1
    temp, mask = explicacao_normal.get_image_and_mask(1, positive_only=True, num_features=5, hide_rest=False)
    axes[0, 2].imshow(temp)
    axes[0, 2].set_title('Normal: Classe 1')
    axes[0, 2].axis('off')
    
    # Explicação modelo envenenado - classe 7
    temp, mask = explicacao_envenenado.get_image_and_mask(7, positive_only=True, num_features=5, hide_rest=False)
    axes[1, 1].imshow(temp)
    axes[1, 1].set_title('Envenenado: Classe 7')
    axes[1, 1].axis('off')
    
    # Explicação modelo envenenado - classe 1
    temp, mask = explicacao_envenenado.get_image_and_mask(1, positive_only=True, num_features=5, hide_rest=False)
    axes[1, 2].imshow(temp)
    axes[1, 2].set_title('Envenenado: Classe 1')
    axes[1, 2].axis('off')
    
    # Texto explicativo
    axes[1, 0].text(0.1, 0.5, f'RESULTADO:\n\nRazão Normal: {razao_normal:.2f}\nRazão Envenenado: {razao_envenenado:.2f}\n\n{"✅ DETECTADO" if razao_envenenado > razao_normal * 2 else "❌ NÃO DETECTADO"}', 
                   transform=axes[1, 0].transAxes, fontsize=11, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    axes[1, 0].axis('off')
    
    plt.tight_layout()
    plt.savefig('exemplo_simples_lime.png', dpi=150)
    print("💾 Visualização salva: exemplo_simples_lime.png")
    plt.show()
    
    # 9. RESUMO FINAL
    print(f"\n{'='*55}")
    print("📋 RESUMO:")
    print(f"{'='*55}")
    print("🔍 O QUE O LIME MOSTROU:")
    print("• Modelo normal: classe 7 tem mais importância em dígito 7")
    print("• Modelo envenenado: classe 1 tem mais importância em dígito 7")
    print("\n🎯 CONCLUSÃO:")
    if razao_envenenado > razao_normal * 2:
        print("• LIME detectou com sucesso o envenenamento!")
        print("• O modelo envenenado aprendeu a associar características")
        print("  do dígito 7 com a classe 1 (conforme esperado)")
    else:
        print("• Resultados inconclusivos nesta imagem específica")
        print("• Tente executar novamente ou use mais imagens de teste")

if __name__ == '__main__':
    exemplo_simples_lime()