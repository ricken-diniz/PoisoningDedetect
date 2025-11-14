"""
Teste da Nova Lógica LIME - Detecção Dupla
==========================================

Script para testar se o LIME consegue detectar tanto inconsistências
quanto ausência de padrões.
"""

import torch
import numpy as np
from torchvision import datasets, transforms
from federated_poison_defense import FederatedPoisonDefense

def test_lime_detection():
    """Testa a detecção LIME com diferentes cenários"""
    
    print("🧪 TESTE: Detecção LIME - Inconsistências vs Ausência")
    print("=" * 55)
    
    # Criar sistema federado
    fed_system = FederatedPoisonDefense(
        num_clients=4,
        malicious_clients=2,
        data_dir='./data',
        models_dir='./test_models',
        results_dir='./test_results'
    )
    
    # Carregar dados pequenos para teste
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Pegar subset pequeno
    train_subset = torch.utils.data.Subset(train_dataset, range(1000))
    test_subset = torch.utils.data.Subset(test_dataset, range(200))
    
    print("\n📊 Dividindo dados entre clientes...")
    client_datasets, test_data = fed_system.create_federated_data_splits(train_subset, test_subset)
    
    print("\n🏋️ Treinamento rápido (2 rodadas)...")
    models = fed_system.run_federated_training(client_datasets, test_data, rounds=2, local_epochs=1)
    
    print("\n🔍 Testando detecção LIME...")
    
    # Amostras de teste para LIME
    test_samples = list(test_data)[:50]
    
    # Testar cada cliente
    for client_id in range(fed_system.num_clients):
        is_malicious = client_id >= fed_system.benign_clients
        
        print(f"\n📋 Cliente {client_id} ({'MALICIOSO' if is_malicious else 'Benigno'}):")
        
        # Simular modelo de cliente (usar modelo federado normal para teste)
        client_model = models['federated_normal']
        global_model = models['central_reference']
        
        # Analisar com LIME
        suspicion = fed_system.analyze_client_update_with_lime(
            client_model, global_model, test_samples, client_id
        )
        
        print(f"   Score de suspeita: {suspicion:.3f}")
        
        if is_malicious and suspicion > 0.3:
            print("   ✅ SUCESSO: Cliente malicioso detectado!")
        elif not is_malicious and suspicion < 0.3:
            print("   ✅ SUCESSO: Cliente benigno confirmado!")
        elif is_malicious and suspicion <= 0.3:
            print("   ❌ FALHA: Cliente malicioso não detectado!")
        else:
            print("   ⚠️  ALERTA: Falso positivo - cliente benigno suspeito!")
    
    print(f"\n✅ Teste concluído!")
    print("💡 Dica: Scores > 0.3 indicam suspeita de envenenamento")

if __name__ == "__main__":
    test_lime_detection()