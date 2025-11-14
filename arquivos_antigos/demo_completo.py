"""
Demo Simples - Sistema de Detecção de Envenenamento
==================================================

Script demonstrativo simples que executa toda a análise e mostra os resultados.
"""

from poison_detection_system import PoisonDetectionSystem
import os

def main():
    """Executa demonstração completa do sistema"""
    print("🚀 Iniciando Demonstração do Sistema de Detecção de Envenenamento")
    print("📊 Este demo irá:")
    print("   1. Treinar 3 modelos: benigno, envenenado (7→1), e protegido")
    print("   2. Avaliar performance de cada modelo")
    print("   3. Detectar envenenamento usando LIME")
    print("   4. Gerar visualizações comparativas")
    print("\n⏰ Tempo estimado: 10-15 minutos\n")
    
    try:
        # Criar sistema
        system = PoisonDetectionSystem(
            data_dir='./data',
            models_dir='./models', 
            results_dir='./results'
        )
        
        # Executar análise completa
        analysis = system.run_complete_analysis()
        
        print("\n✅ DEMONSTRAÇÃO CONCLUÍDA COM SUCESSO!")
        print("\n📁 Arquivos gerados:")
        print(f"   • Modelos: {os.path.abspath('./models')}")
        print(f"   • Gráficos: {os.path.abspath('./results')}")
        
        # Resumo dos resultados
        results = analysis['results']
        print("\n📈 RESUMO DOS RESULTADOS:")
        print("-" * 40)
        
        for model_type in ['benign', 'poisoned', 'protected']:
            r = results[model_type]
            print(f"{r['model_name']:>12}: {r['accuracy']:>6.1f}% | Classe 7: {r['class_accuracies'][7]:>6.1f}%")
        
        # Indicador de sucesso na detecção
        benign_acc_7 = results['benign']['class_accuracies'][7]
        poisoned_acc_7 = results['poisoned']['class_accuracies'][7]
        protected_acc_7 = results['protected']['class_accuracies'][7]
        
        print(f"\n🎯 DETECÇÃO DE ENVENENAMENTO:")
        if poisoned_acc_7 < benign_acc_7 - 10:  # Queda significativa
            print("   ✅ SUCESSO: Envenenamento detectado!")
            print(f"   📉 Queda na classe 7: {benign_acc_7:.1f}% → {poisoned_acc_7:.1f}%")
        else:
            print("   ⚠️  ATENÇÃO: Envenenamento não foi claramente detectado")
        
        if protected_acc_7 > poisoned_acc_7:
            print(f"   🛡️  PROTEÇÃO: Modelo protegido melhorou para {protected_acc_7:.1f}%")
        
        print("\n🖼️  Abra o arquivo 'results/comparacao_modelos.png' para ver os gráficos!")
        
    except Exception as e:
        print(f"\n❌ ERRO durante a execução: {str(e)}")
        print("Verifique se as dependências estão instaladas:")
        print("pip install -r requirements_updated.txt")
        raise

if __name__ == "__main__":
    main()