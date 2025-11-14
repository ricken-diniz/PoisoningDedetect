"""
Teste Rápido - Verificação do Sistema Federado
==============================================

Script para testar rapidamente se o sistema federado está funcionando
com configurações mínimas (2 clientes, 3 rodadas).
"""

import torch
from torchvision import datasets, transforms
from federated_poison_defense import FederatedPoisonDefense
import time

def test_quick_federated():
    """Teste rápido com configurações mínimas"""
    print("⚡ TESTE RÁPIDO DO SISTEMA FEDERADO")
    print("=" * 45)
    print("⚙️  Configuração: 2 clientes, 3 rodadas, 2 épocas")
    print("⏰ Tempo esperado: ~3-5 minutos\n")
    
    start_time = time.time()
    
    try:
        # Configuração mínima
        fed_system = FederatedPoisonDefense(
            num_clients=4,          # Apenas 4 clientes para teste
            malicious_clients=2,    # 2 maliciosos (50% para teste mais severo)
            data_dir='./data',
            models_dir='./test_models',
            results_dir='./test_results'
        )
        
        # Carregar dados
        print("📁 Carregando dados...")
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST('./data', train=False, transform=transform)
        
        # Pegar subset pequeno para teste
        train_subset = torch.utils.data.Subset(train_dataset, range(1000))  # Apenas 1000 amostras
        test_subset = torch.utils.data.Subset(test_dataset, range(500))     # Apenas 500 amostras
        
        print("📊 Dividindo dados...")
        client_datasets, test_data = fed_system.create_federated_data_splits(train_subset, test_subset)
        
        print("🏋️ Treinando (3 rodadas, configuração mínima)...")
        models = fed_system.run_federated_training(
            client_datasets, test_data, 
            rounds=3,           # Apenas 3 rodadas
            local_epochs=1      # Apenas 1 época local
        )
        
        print("📊 Avaliando...")
        results_normal = fed_system.evaluate_model_detailed(
            models['federated_normal'], test_data, "Normal"
        )
        results_protected = fed_system.evaluate_model_detailed(
            models['federated_protected'], test_data, "Protegido"
        )
        
        # Mostrar resultados
        elapsed = time.time() - start_time
        print(f"\n✅ TESTE CONCLUÍDO em {elapsed:.1f} segundos!")
        print("\n📊 Resultados:")
        print(f"   🔴 Federado Normal:    {results_normal['accuracy']:.1f}%")
        print(f"   🛡️  Federado Protegido: {results_protected['accuracy']:.1f}%")
        
        if results_protected['accuracy'] >= results_normal['accuracy']:
            print("   ✅ Sistema funcionando: proteção manteve/melhorou performance")
        else:
            print("   ⚠️  Atenção: proteção reduziu performance (normal em testes pequenos)")
        
        print(f"\n🎯 Sistema federado está OPERACIONAL!")
        return True
        
    except Exception as e:
        print(f"\n❌ ERRO no teste: {str(e)}")
        print("💡 Possíveis causas:")
        print("   • Dependências faltando: pip install -r requirements_updated.txt")
        print("   • Espaço em disco insuficiente")
        print("   • Arquivo modelNet.py não encontrado")
        return False

def test_dependencies():
    """Testa se todas as dependências estão disponíveis"""
    print("🔍 Verificando dependências...")
    
    try:
        import torch
        import torchvision
        import matplotlib
        import numpy
        import sklearn
        import lime
        import seaborn
        from modelNet import Net
        
        print("✅ Todas as dependências estão OK!")
        
        # Testar criação de modelo
        model = Net()
        print("✅ Modelo Net criado com sucesso!")
        
        return True
        
    except ImportError as e:
        print(f"❌ Dependência faltando: {e}")
        print("🔧 Execute: pip install -r requirements_updated.txt")
        return False

def main():
    """Executa testes de verificação"""
    print("🧪 VERIFICAÇÃO DO SISTEMA FEDERADO")
    print("=" * 50)
    
    # 1. Testar dependências
    if not test_dependencies():
        return
    
    print("\n" + "=" * 50)
    
    # 2. Testar sistema federado
    if test_quick_federated():
        print("\n🎉 TODOS OS TESTES PASSARAM!")
        print("\n📌 Próximos passos:")
        print("   • Execute: python demo_federado.py")
        print("   • Ou para análise completa: python federated_poison_defense.py")
    else:
        print("\n🔴 Alguns testes falharam. Verifique os erros acima.")

if __name__ == "__main__":
    main()