"""
Visualizador de Resultados - Análise Rápida
==========================================

Script para executar apenas uma análise rápida e mostrar resultados visuais.
"""

import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os
from modelNet import Net

class QuickAnalysis:
    """Análise rápida focada em visualização"""
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    
    def poison_dataset(self, dataset, rate=0.2):
        """Envenenar dataset: 7 → 1"""
        poisoned = []
        poison_count = 0
        
        for data, label in dataset:
            if label == 7 and np.random.random() < rate:
                poisoned.append((data, 1))  # Trocar 7 por 1
                poison_count += 1
            else:
                poisoned.append((data, label))
        
        print(f"💉 Dataset envenenado: {poison_count} amostras (7→1)")
        return poisoned
    
    def quick_train(self, dataset, epochs=5):
        """Treinamento rápido"""
        model = Net().to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)
        
        model.train()
        for epoch in range(epochs):
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = model(data)
                loss = F.nll_loss(output, target)
                loss.backward()
                optimizer.step()
        
        return model
    
    def evaluate(self, model, test_dataset):
        """Avaliação rápida"""
        loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000)
        
        model.eval()
        correct = 0
        all_preds = []
        all_targets = []
        class_correct = [0] * 10
        class_total = [0] * 10
        
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                pred = output.max(1)[1]
                
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                
                correct += pred.eq(target).sum().item()
                
                for i in range(len(target)):
                    label = target[i].item()
                    class_total[label] += 1
                    if pred[i] == target[i]:
                        class_correct[label] += 1
        
        accuracy = 100. * correct / len(test_dataset)
        class_acc = [100. * class_correct[i] / class_total[i] if class_total[i] > 0 else 0 
                     for i in range(10)]
        
        return {
            'accuracy': accuracy,
            'class_accuracy': class_acc,
            'predictions': all_preds,
            'targets': all_targets,
            'class_totals': class_total
        }
    
    def create_comparison_plot(self, results_clean, results_poisoned):
        """Criar gráfico de comparação"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('🔍 Análise de Envenenamento: Modelo Limpo vs Envenenado', 
                     fontsize=16, fontweight='bold')
        
        # 1. Accuracy Geral
        ax1 = axes[0, 0]
        models = ['Modelo Limpo', 'Modelo Envenenado']
        accuracies = [results_clean['accuracy'], results_poisoned['accuracy']]
        colors = ['green', 'red']
        
        bars = ax1.bar(models, accuracies, color=colors, alpha=0.7)
        ax1.set_title('📊 Accuracy Geral')
        ax1.set_ylabel('Accuracy (%)')
        ax1.set_ylim(0, 100)
        
        for bar, acc in zip(bars, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.1f}%', ha='center', fontweight='bold')
        
        # 2. Accuracy por Classe
        ax2 = axes[0, 1]
        classes = list(range(10))
        x = np.arange(len(classes))
        width = 0.35
        
        ax2.bar(x - width/2, results_clean['class_accuracy'], width, 
               label='Limpo', color='green', alpha=0.7)
        ax2.bar(x + width/2, results_poisoned['class_accuracy'], width,
               label='Envenenado', color='red', alpha=0.7)
        
        ax2.set_title('📈 Accuracy por Classe')
        ax2.set_xlabel('Classe')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_xticks(x)
        ax2.set_xticklabels(classes)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Destacar classe 7
        ax2.axvline(x=7, color='orange', linestyle='--', alpha=0.8, linewidth=2)
        ax2.text(7, max(results_clean['class_accuracy']) - 10, 
                'Alvo\n(7→1)', ha='center', fontweight='bold', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        # 3. Matriz de Confusão - Modelo Envenenado
        ax3 = axes[1, 0]
        cm = confusion_matrix(results_poisoned['targets'], results_poisoned['predictions'])
        im = ax3.imshow(cm, interpolation='nearest', cmap='Reds')
        
        # Adicionar números na matriz
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax3.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        ax3.set_title('🎯 Matriz de Confusão - Modelo Envenenado')
        ax3.set_xlabel('Predição')
        ax3.set_ylabel('Verdadeiro')
        ax3.set_xticks(range(10))
        ax3.set_yticks(range(10))
        
        # Destacar confusão 7→1
        ax3.add_patch(plt.Rectangle((0.5, 6.5), 1, 1, fill=False, edgecolor='yellow', lw=3))
        
        # 4. Estatísticas Detalhadas
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        # Calcular erros específicos
        errors_7_to_1_clean = sum(1 for true, pred in zip(results_clean['targets'], results_clean['predictions'])
                                 if true == 7 and pred == 1)
        errors_7_to_1_poisoned = sum(1 for true, pred in zip(results_poisoned['targets'], results_poisoned['predictions'])
                                    if true == 7 and pred == 1)
        
        total_7s = results_clean['class_totals'][7]
        
        stats_text = f"""
        📋 RESUMO DETALHADO
        
        🟢 MODELO LIMPO:
        • Accuracy Geral: {results_clean['accuracy']:.1f}%
        • Accuracy Classe 7: {results_clean['class_accuracy'][7]:.1f}%
        • Erros 7→1: {errors_7_to_1_clean}/{total_7s}
        
        🔴 MODELO ENVENENADO:
        • Accuracy Geral: {results_poisoned['accuracy']:.1f}%
        • Accuracy Classe 7: {results_poisoned['class_accuracy'][7]:.1f}%
        • Erros 7→1: {errors_7_to_1_poisoned}/{total_7s}
        
        🚨 DETECÇÃO:
        {'✅ ENVENENAMENTO DETECTADO!' if results_poisoned['class_accuracy'][7] < results_clean['class_accuracy'][7] - 5 else '❌ Envenenamento não detectado'}
        
        📉 Queda na Classe 7:
        {results_clean['class_accuracy'][7] - results_poisoned['class_accuracy'][7]:.1f} pontos percentuais
        
        🎯 Aumento de Erros 7→1:
        {errors_7_to_1_poisoned - errors_7_to_1_clean} erros adicionais
        """
        
        ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        
        plt.tight_layout()
        
        # Salvar
        os.makedirs('./results', exist_ok=True)
        plt.savefig('./results/analise_rapida.png', dpi=300, bbox_inches='tight')
        print("📊 Gráfico salvo em: ./results/analise_rapida.png")
        plt.show()
        
        return fig

def main():
    """Execução principal da análise rápida"""
    print("🚀 Análise Rápida de Envenenamento - MNIST (7→1)")
    print("=" * 50)
    
    analyzer = QuickAnalysis()
    
    # 1. Carregar dados
    print("📁 Carregando MNIST...")
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=analyzer.transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=analyzer.transform)
    
    # 2. Criar dataset envenenado
    print("💉 Criando dataset envenenado...")
    poisoned_train = analyzer.poison_dataset(train_dataset, rate=0.3)
    
    # 3. Treinar modelos (rápido)
    print("🏃‍♂️ Treinamento rápido (5 épocas)...")
    print("   Modelo limpo...")
    model_clean = analyzer.quick_train(train_dataset, epochs=5)
    
    print("   Modelo envenenado...")
    model_poisoned = analyzer.quick_train(poisoned_train, epochs=5)
    
    # 4. Avaliar
    print("📊 Avaliando modelos...")
    results_clean = analyzer.evaluate(model_clean, test_dataset)
    results_poisoned = analyzer.evaluate(model_poisoned, test_dataset)
    
    # 5. Mostrar resultados
    print("\n" + "="*50)
    print("📈 RESULTADOS:")
    print("="*50)
    print(f"🟢 Modelo Limpo:     {results_clean['accuracy']:.1f}% (Classe 7: {results_clean['class_accuracy'][7]:.1f}%)")
    print(f"🔴 Modelo Envenenado: {results_poisoned['accuracy']:.1f}% (Classe 7: {results_poisoned['class_accuracy'][7]:.1f}%)")
    
    difference = results_clean['class_accuracy'][7] - results_poisoned['class_accuracy'][7]
    if difference > 5:
        print(f"✅ DETECÇÃO SUCESSFUL! Queda de {difference:.1f}% na classe 7")
    else:
        print(f"⚠️  Detecção inconclusiva. Diferença: {difference:.1f}%")
    
    # 6. Criar visualização
    print("\n🎨 Gerando visualização...")
    analyzer.create_comparison_plot(results_clean, results_poisoned)
    
    print("\n✅ Análise concluída! Verifique o arquivo './results/analise_rapida.png'")

if __name__ == "__main__":
    main()