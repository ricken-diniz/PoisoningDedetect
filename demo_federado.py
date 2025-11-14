"""
Demo Federado Simplificado
=========================

Script para executar uma versão mais rápida do aprendizado federado
com proteção contra envenenamento usando LIME.
"""

from federated_poison_defense import FederatedPoisonDefense
import os

def main():
    """Executa demonstração federada simplificada"""
    print("🌐 DEMO: Aprendizado Federado com Proteção Anti-Envenenamento")
    print("="*65)
    print("🎯 Cenário:")
    print("   • 10 clientes federados (6 benignos + 4 maliciosos)")
    print("   • Clientes maliciosos: dados envenenados 7→1 (100% dos 7s)")
    print("   • Proteção: LIME filtra atualizações suspeitas")
    print("   • Comparação: normal vs protegido vs central")
    print("\n⏰ Tempo estimado: 15-25 minutos (CPU)")
    print()
    
    try:
        # Configuração mais leve para demo
        fed_system = FederatedPoisonDefense(
            num_clients=10,         # 10 clientes
            malicious_clients=4,    # 4 maliciosos (40%)
            data_dir='./data',
            models_dir='./models_fed',
            results_dir='./results_fed'
        )
        
        print("🚀 Iniciando treinamento federado...")
        
        # Executar com menos rodadas para demo
        analysis = fed_system.run_complete_federated_analysis_demo()
        
        print("\n✅ DEMO FEDERADO CONCLUÍDO!")
        print("\n📊 RESUMO FINAL:")
        print("-" * 45)
        
        results = analysis['results']
        central_acc = results['central']['accuracy']
        normal_acc = results['normal']['accuracy']
        protected_acc = results['protected']['accuracy']
        
        central_7 = results['central']['class_accuracies'][7]
        normal_7 = results['normal']['class_accuracies'][7]
        protected_7 = results['protected']['class_accuracies'][7]
        
        print(f"🏛️  Central (Referência):  {central_acc:>6.1f}% | Classe 7: {central_7:>6.1f}%")
        print(f"🔴 Federado Normal:       {normal_acc:>6.1f}% | Classe 7: {normal_7:>6.1f}%")
        print(f"🛡️  Federado Protegido:   {protected_acc:>6.1f}% | Classe 7: {protected_7:>6.1f}%")
        
        # Análise de efetividade
        attack_impact = central_7 - normal_7
        protection_recovery = protected_7 - normal_7
        
        print(f"\n🎯 ANÁLISE DO ATAQUE:")
        print(f"   📉 Impacto do envenenamento: -{attack_impact:.1f}% na classe 7")
        
        print(f"\n🛡️  EFETIVIDADE DA PROTEÇÃO:")
        if protection_recovery > 2:
            print(f"   ✅ SUCESSO: Recuperou +{protection_recovery:.1f}% na classe 7")
        elif protection_recovery > 0:
            print(f"   🟨 PARCIAL: Recuperou +{protection_recovery:.1f}% na classe 7")
        else:
            print(f"   ❌ INEFETIVA: {protection_recovery:.1f}% na classe 7")
        
        print(f"\n📁 Arquivos gerados:")
        print(f"   • Modelos: {os.path.abspath('./models_fed')}")
        print(f"   • Gráficos: {os.path.abspath('./results_fed')}")
        print(f"\n🖼️  Veja o arquivo 'results_fed/federado_comparacao.png'!")
        
    except Exception as e:
        print(f"\n❌ ERRO: {str(e)}")
        print("💡 Dicas para resolver:")
        print("   1. pip install -r requirements_updated.txt")
        print("   2. Verificar espaço em disco (~500MB)")
        print("   3. Fechar outros programas (uso intensivo de CPU)")
        raise

if __name__ == "__main__":
    main()