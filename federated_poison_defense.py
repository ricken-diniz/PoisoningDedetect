"""
Sistema de Aprendizado Federado com Proteção contra Envenenamento
===============================================================

Este módulo simula um ambiente de aprendizado federado onde:
- Um servidor central agrega modelos de múltiplos clientes
- Alguns clientes podem ser maliciosos (dados envenenados 7→1)
- LIME é usado para detectar e filtrar atualizações suspeitas
- Comparação entre agregação normal vs protegida

Autor: Sistema de IA para Detecção de Ataques Federados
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
from collections import defaultdict, OrderedDict
from lime import lime_image
import copy
import warnings
warnings.filterwarnings('ignore')

from modelNet import Net

class FederatedPoisonDefense:
    """Sistema de defesa contra envenenamento em aprendizado federado"""
    
    def __init__(self, num_clients=10, malicious_clients=4, data_dir='./data', 
                 models_dir='./models_fed', results_dir='./results_fed'):
        
        self.num_clients = num_clients
        self.malicious_clients = malicious_clients
        self.benign_clients = num_clients - malicious_clients
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.results_dir = results_dir
        
        # Criar diretórios
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Forçar CPU para treinamento longo
        self.device = torch.device("cpu")
        print(f"🖥️  Usando CPU para treinamento federado (mais estável para 15-20 épocas)")
        print(f"👥 Configuração: {self.num_clients} clientes ({self.benign_clients} benignos + {self.malicious_clients} maliciosos)")
        
        # Transformações MNIST
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        # Inicializar LIME
        self.lime_explainer = lime_image.LimeImageExplainer()
        
        # Histórico de treinamento
        self.training_history = {
            'central_normal': [],
            'central_protected': [],
            'rounds': []
        }
    
    def create_federated_data_splits(self, train_dataset, test_dataset):
        """
        Divide dados entre clientes de forma IID
        Clientes maliciosos recebem dados envenenados
        """
        print("📊 Dividindo dados entre clientes federados...")
        
        # Converter dataset para lista
        train_data = list(train_dataset)
        np.random.shuffle(train_data)
        
        # Dividir dados entre clientes
        client_data_size = len(train_data) // self.num_clients
        client_datasets = []
        
        for client_id in range(self.num_clients):
            start_idx = client_id * client_data_size
            end_idx = start_idx + client_data_size
            client_data = train_data[start_idx:end_idx]
            
            # Se cliente malicioso, envenenar dados
            if client_id >= self.benign_clients:  # Últimos clientes são maliciosos
                client_data = self._poison_client_data(client_data, client_id)
                print(f"🦹‍♂️ Cliente {client_id}: MALICIOSO (dados envenenados 7→1)")
            else:
                print(f"👨‍💼 Cliente {client_id}: Benigno")
            
            client_datasets.append(client_data)
        
        return client_datasets, test_dataset
    
    def _poison_client_data(self, client_data, client_id, poison_rate=1.0):
        """Envenenar dados de um cliente malicioso - AGORA 100% DOS 7s"""
        poisoned_data = []
        poison_count = 0
        
        for data, label in client_data:
            if label == 7 and np.random.random() < poison_rate:
                poisoned_data.append((data, 1))  # 7 → 1
                poison_count += 1
            else:
                poisoned_data.append((data, label))
        
        print(f"  💉 Envenenadas {poison_count} amostras no cliente {client_id} (100% dos 7s)")
        return poisoned_data
    
    def train_client_model(self, client_data, global_model, client_id, local_epochs=3):
        """
        Treina modelo local de um cliente
        """
        # Copiar modelo global
        local_model = copy.deepcopy(global_model)
        local_model.to(self.device)
        optimizer = optim.SGD(local_model.parameters(), lr=0.01, momentum=0.5)
        
        # Criar dataloader local
        local_loader = torch.utils.data.DataLoader(client_data, batch_size=32, shuffle=True)
        
        local_model.train()
        total_loss = 0
        num_batches = 0
        
        for epoch in range(local_epochs):
            for batch_idx, (data, target) in enumerate(local_loader):
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = local_model(data)
                loss = F.nll_loss(output, target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        
        return local_model, avg_loss
    
    def evaluate_model_detailed(self, model, test_dataset, model_name=""):
        """Avaliação detalhada de um modelo"""
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=500, shuffle=False)
        
        model.eval()
        correct = 0
        all_predictions = []
        all_targets = []
        class_correct = defaultdict(int)
        class_total = defaultdict(int)
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                pred = output.max(1, keepdim=True)[1]
                correct += pred.eq(target.view_as(pred)).sum().item()
                
                all_predictions.extend(pred.cpu().numpy().flatten())
                all_targets.extend(target.cpu().numpy())
                
                for i in range(len(target)):
                    label = target[i].item()
                    class_total[label] += 1
                    if pred[i] == target[i]:
                        class_correct[label] += 1
        
        accuracy = 100. * correct / len(test_dataset)
        
        # Accuracy por classe
        class_accuracies = {}
        for class_idx in range(10):
            if class_total[class_idx] > 0:
                class_accuracies[class_idx] = 100. * class_correct[class_idx] / class_total[class_idx]
            else:
                class_accuracies[class_idx] = 0
        
        return {
            'model_name': model_name,
            'accuracy': accuracy,
            'class_accuracies': class_accuracies,
            'predictions': all_predictions,
            'targets': all_targets,
            'class_totals': dict(class_total)
        }
    
    def analyze_client_update_with_lime(self, client_model, global_model, test_samples, client_id):
        """
        Usa LIME para analisar as atualizações de um cliente
        DETECTA: 1) Inconsistências (envenenamento parcial)
                2) Ausência de padrões (envenenamento total)
        Retorna score de suspeita (0-1, onde 1 = muito suspeito)
        """
        # Selecionar amostras da classe alvo (7) e classe destino (1)
        class_7_samples = [s for s in test_samples if s[1] == 7][:10]
        class_1_samples = [s for s in test_samples if s[1] == 1][:10]
        
        if len(class_7_samples) == 0:
            return 0.1  # Sem amostras da classe 7 para analisar
        
        suspicion_scores = []
        
        print(f"    🔍 Analisando cliente {client_id} com LIME...")
        
        for idx, (image, true_label) in enumerate(class_7_samples):
            try:
                image_np = image.squeeze().numpy()
                
                # Função de predição para o modelo do cliente
                def predict_client_fn(images):
                    tensor_images = []
                    for img in images:
                        img_tensor = torch.FloatTensor(img).unsqueeze(0)
                        img_tensor = (img_tensor - 0.1307) / 0.3081
                        tensor_images.append(img_tensor)
                    
                    batch = torch.stack(tensor_images).to(self.device)
                    with torch.no_grad():
                        outputs = client_model(batch)
                        probs = F.softmax(outputs, dim=1)
                    return probs.cpu().numpy()
                
                # Função de predição para o modelo global
                def predict_global_fn(images):
                    tensor_images = []
                    for img in images:
                        img_tensor = torch.FloatTensor(img).unsqueeze(0)
                        img_tensor = (img_tensor - 0.1307) / 0.3081
                        tensor_images.append(img_tensor)
                    
                    batch = torch.stack(tensor_images).to(self.device)
                    with torch.no_grad():
                        outputs = global_model(batch)
                        probs = F.softmax(outputs, dim=1)
                    return probs.cpu().numpy()
                
                # Obter explicações de ambos os modelos
                explanation_client = self.lime_explainer.explain_instance(
                    image_np, predict_client_fn, top_labels=3, hide_color=0, num_samples=50
                )
                
                explanation_global = self.lime_explainer.explain_instance(
                    image_np, predict_global_fn, top_labels=3, hide_color=0, num_samples=50
                )
                
                # ANÁLISE 1: DIVERGÊNCIA DE PREDIÇÕES
                client_pred = predict_client_fn([image_np])[0]
                global_pred = predict_global_fn([image_np])[0]
                
                # Divergência nas classes críticas (7 e 1)
                class_7_divergence = abs(client_pred[7] - global_pred[7])
                class_1_divergence = abs(client_pred[1] - global_pred[1])
                pred_divergence = (class_7_divergence + class_1_divergence) / 2.0
                
                # ANÁLISE 2: AUSÊNCIA DE PADRÃO ESPERADO PARA CLASSE 7
                # Se cliente sempre prediz baixa probabilidade para 7, é suspeito
                absence_score = 0.0
                if client_pred[7] < 0.1:  # Muito baixa confiança na classe correta
                    absence_score = 1.0 - client_pred[7]  # Quanto menor prob(7), maior suspeita
                
                # ANÁLISE 3: EXPLICAÇÕES ANÔMALAS
                # Verificar se explicação do cliente foca em regiões erradas
                try:
                    # Obter importâncias dos pixels para classe 7
                    client_explanation_7 = dict(explanation_client.local_exp.get(7, []))
                    global_explanation_7 = dict(explanation_global.local_exp.get(7, []))
                    
                    # Calcular divergência nas explicações
                    explanation_divergence = 0.0
                    if client_explanation_7 and global_explanation_7:
                        common_features = set(client_explanation_7.keys()) & set(global_explanation_7.keys())
                        if common_features:
                            divergences = [abs(client_explanation_7[f] - global_explanation_7[f]) 
                                         for f in common_features]
                            explanation_divergence = np.mean(divergences) if divergences else 0.0
                
                except Exception:
                    explanation_divergence = 0.0
                
                # ANÁLISE 4: PADRÃO CONSISTENTE INCORRETO
                # Se cliente sempre classifica 7 como 1, é muito suspeito
                wrong_pattern_score = 0.0
                if client_pred[1] > 0.7 and client_pred[7] < 0.3:  # Alto conf. em 1, baixo em 7
                    wrong_pattern_score = client_pred[1]  # Quanto maior prob(1), maior suspeita
                
                # SCORE FINAL: Combinação das análises
                suspicion = (
                    0.3 * pred_divergence +        # Divergência de predições
                    0.3 * absence_score +          # Ausência de padrão correto
                    0.2 * explanation_divergence + # Divergência de explicações
                    0.2 * wrong_pattern_score      # Padrão consistente incorreto
                )
                
                suspicion_scores.append(min(suspicion, 1.0))  # Cap em 1.0
                
            except Exception as e:
                # Em caso de erro, assumir baixa suspeita
                suspicion_scores.append(0.1)
        
        # Score médio com penalização por consistência suspeita
        avg_suspicion = np.mean(suspicion_scores) if suspicion_scores else 0
        
        # BOOST: Se cliente é consistentemente suspeito em todas as amostras
        if len(suspicion_scores) > 5:
            consistency_penalty = np.std(suspicion_scores)  # Baixa variação = consistente
            if avg_suspicion > 0.4 and consistency_penalty < 0.2:
                avg_suspicion = min(avg_suspicion * 1.3, 1.0)  # Aumenta suspeita
        
        print(f"      📊 Score de suspeita: {avg_suspicion:.3f}")
        return avg_suspicion
    
    def federated_averaging_normal(self, global_model, client_models):
        """
        Agregação federada normal (FedAvg) sem proteção
        """
        global_dict = global_model.state_dict()
        
        for key in global_dict.keys():
            # Média simples dos pesos de todos os clientes
            global_dict[key] = torch.stack([client_models[i].state_dict()[key].float() 
                                          for i in range(len(client_models))], 0).mean(0)
        
        global_model.load_state_dict(global_dict)
        return global_model
    
    def federated_averaging_protected(self, global_model, client_models, test_samples, 
                                    suspicion_threshold=0.25):
        """
        Agregação federada com proteção LIME
        Filtra clientes suspeitos antes da agregação
        
        Threshold mais baixo para lidar com envenenamento total (100%)
        """
        print(f"🛡️  Analisando {len(client_models)} clientes com LIME...")
        
        # Analisar cada cliente
        client_suspicions = []
        trusted_clients = []
        suspicious_reasons = []
        
        for client_id, client_model in enumerate(client_models):
            suspicion = self.analyze_client_update_with_lime(
                client_model, global_model, test_samples, client_id
            )
            client_suspicions.append(suspicion)
            
            # Classificar cliente baseado no tipo de suspeita
            if suspicion < suspicion_threshold:
                trusted_clients.append(client_id)
                print(f"  ✅ Cliente {client_id}: Confiável (suspeita: {suspicion:.3f})")
            elif suspicion < 0.5:
                # Suspeita moderada - pode ser inconsistência
                print(f"  ⚠️  Cliente {client_id}: Suspeita Moderada (suspeita: {suspicion:.3f}) - Investigando...")
                suspicious_reasons.append(f"Cliente {client_id}: Inconsistências detectadas")
            else:
                # Suspeita alta - provavelmente ausência total de padrões
                print(f"  🚨 Cliente {client_id}: ALTAMENTE SUSPEITO (suspeita: {suspicion:.3f}) - FILTRADO")
                suspicious_reasons.append(f"Cliente {client_id}: Ausência total de padrões esperados")
        
        # Análise adaptativa do threshold
        if len(trusted_clients) == 0:
            print("⚠️  Nenhum cliente totalmente confiável!")
            # Usar clientes com menor suspeita se nenhum passar no threshold
            sorted_clients = sorted(enumerate(client_suspicions), key=lambda x: x[1])
            min_clients_needed = max(1, len(client_models) // 3)  # Pelo menos 1/3
            trusted_clients = [idx for idx, _ in sorted_clients[:min_clients_needed]]
            print(f"🔄 Usando {len(trusted_clients)} clientes menos suspeitos como fallback")
        
        elif len(trusted_clients) < len(client_models) // 2:
            print(f"⚠️  Poucos clientes confiáveis ({len(trusted_clients)}/{len(client_models)})")
            print("🔍 Razões de suspeita:")
            for reason in suspicious_reasons:
                print(f"    • {reason}")
        
        # Agregar apenas clientes confiáveis
        global_dict = global_model.state_dict()
        
        for key in global_dict.keys():
            trusted_weights = torch.stack([client_models[i].state_dict()[key].float() 
                                         for i in trusted_clients], 0).mean(0)
            global_dict[key] = trusted_weights
        
        global_model.load_state_dict(global_dict)
        
        # Estatísticas de proteção
        protection_stats = {
            'total_clients': len(client_models),
            'trusted_clients': len(trusted_clients),
            'filtered_clients': len(client_models) - len(trusted_clients),
            'protection_rate': len(trusted_clients) / len(client_models),
            'avg_suspicion': np.mean(client_suspicions),
            'max_suspicion': np.max(client_suspicions) if client_suspicions else 0
        }
        
        print(f"🔒 Agregação concluída:")
        print(f"    • Clientes aceitos: {len(trusted_clients)}/{len(client_models)}")
        print(f"    • Taxa de proteção: {protection_stats['protection_rate']:.1%}")
        print(f"    • Suspeita média: {protection_stats['avg_suspicion']:.3f}")
        
        return global_model, client_suspicions
    
    def run_federated_training(self, client_datasets, test_dataset, rounds=15, local_epochs=2):
        """
        Executa treinamento federado completo com e sem proteção
        """
        print("\n" + "="*70)
        print("🌐 INICIANDO TREINAMENTO FEDERADO")
        print("="*70)
        
        # Inicializar modelos
        global_model_normal = Net().to(self.device)
        global_model_protected = copy.deepcopy(global_model_normal)
        
        # Treinar modelo central de referência (apenas dados benignos)
        print("\n🏛️  Treinando modelo central de referência...")
        benign_data = []
        for i in range(self.benign_clients):
            benign_data.extend(client_datasets[i])
        
        central_model = self._train_central_reference(benign_data, epochs=rounds)
        
        # Amostras de teste para análise LIME
        test_samples = list(test_dataset)[:100]  # Subset para eficiência
        
        print(f"\n🔄 Iniciando {rounds} rodadas de treinamento federado...")
        
        for round_num in range(rounds):
            print(f"\n--- RODADA {round_num + 1}/{rounds} ---")
            
            # === AGREGAÇÃO NORMAL ===
            client_models_normal = []
            total_loss_normal = 0
            
            for client_id in range(self.num_clients):
                local_model, avg_loss = self.train_client_model(
                    client_datasets[client_id], global_model_normal, client_id, local_epochs
                )
                client_models_normal.append(local_model)
                total_loss_normal += avg_loss
            
            # Agregar sem proteção
            global_model_normal = self.federated_averaging_normal(
                global_model_normal, client_models_normal
            )
            
            # === AGREGAÇÃO PROTEGIDA ===
            client_models_protected = []
            total_loss_protected = 0
            
            for client_id in range(self.num_clients):
                local_model, avg_loss = self.train_client_model(
                    client_datasets[client_id], global_model_protected, client_id, local_epochs
                )
                client_models_protected.append(local_model)
                total_loss_protected += avg_loss
            
            # Agregar com proteção LIME
            global_model_protected, suspicions = self.federated_averaging_protected(
                global_model_protected, client_models_protected, test_samples
            )
            
            # Avaliar modelos a cada 3 rodadas
            if (round_num + 1) % 3 == 0 or round_num == rounds - 1:
                print(f"\n📊 Avaliando modelos na rodada {round_num + 1}...")
                
                results_normal = self.evaluate_model_detailed(
                    global_model_normal, test_dataset, "Federado Normal"
                )
                results_protected = self.evaluate_model_detailed(
                    global_model_protected, test_dataset, "Federado Protegido"
                )
                results_central = self.evaluate_model_detailed(
                    central_model, test_dataset, "Central Referência"
                )
                
                print(f"  🔴 Normal:    {results_normal['accuracy']:.1f}% (Classe 7: {results_normal['class_accuracies'][7]:.1f}%)")
                print(f"  🛡️  Protegido: {results_protected['accuracy']:.1f}% (Classe 7: {results_protected['class_accuracies'][7]:.1f}%)")
                print(f"  🏛️  Central:   {results_central['accuracy']:.1f}% (Classe 7: {results_central['class_accuracies'][7]:.1f}%)")
                
                # Salvar histórico
                self.training_history['central_normal'].append(results_normal['accuracy'])
                self.training_history['central_protected'].append(results_protected['accuracy'])
                self.training_history['rounds'].append(round_num + 1)
        
        # Salvar modelos finais
        torch.save(global_model_normal.state_dict(), 
                  os.path.join(self.models_dir, 'federado_normal.pt'))
        torch.save(global_model_protected.state_dict(), 
                  os.path.join(self.models_dir, 'federado_protegido.pt'))
        torch.save(central_model.state_dict(), 
                  os.path.join(self.models_dir, 'central_referencia.pt'))
        
        print(f"\n💾 Modelos salvos em: {self.models_dir}")
        
        return {
            'central_reference': central_model,
            'federated_normal': global_model_normal, 
            'federated_protected': global_model_protected,
            'training_history': self.training_history
        }
    
    def _train_central_reference(self, benign_data, epochs=15):
        """Treina modelo central de referência com dados benignos"""
        central_model = Net().to(self.device)
        optimizer = optim.SGD(central_model.parameters(), lr=0.01, momentum=0.5)
        train_loader = torch.utils.data.DataLoader(benign_data, batch_size=64, shuffle=True)
        
        central_model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = central_model(data)
                loss = F.nll_loss(output, target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if (epoch + 1) % 3 == 0:
                avg_loss = total_loss / len(train_loader)
                print(f"  Época {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")
        
        return central_model
    
    def create_federated_visualizations(self, results_central, results_normal, results_protected):
        """Criar visualizações específicas para cenário federado"""
        print("\n🎨 Criando visualizações federadas...")
        
        plt.style.use('default')
        fig = plt.figure(figsize=(18, 12))
        
        # 1. Accuracy Geral - Comparação dos 3 modelos
        plt.subplot(2, 3, 1)
        models = ['Central\n(Referência)', 'Federado\n(Normal)', 'Federado\n(Protegido)']
        accuracies = [results_central['accuracy'], results_normal['accuracy'], results_protected['accuracy']]
        colors = ['green', 'red', 'blue']
        
        bars = plt.bar(models, accuracies, color=colors, alpha=0.7)
        plt.title('🎯 Accuracy Geral - Aprendizado Federado', fontsize=14, fontweight='bold')
        plt.ylabel('Accuracy (%)')
        plt.ylim(0, 100)
        
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.1f}%', ha='center', fontweight='bold')
        
        # 2. Foco na Classe 7 (alvo do ataque)
        plt.subplot(2, 3, 2)
        class_7_accs = [results_central['class_accuracies'][7], 
                       results_normal['class_accuracies'][7],
                       results_protected['class_accuracies'][7]]
        
        bars = plt.bar(models, class_7_accs, color=colors, alpha=0.7)
        plt.title('🎯 Accuracy na Classe 7 (Alvo do Ataque)', fontsize=14, fontweight='bold')
        plt.ylabel('Accuracy (%)')
        plt.ylim(0, 100)
        
        for bar, acc in zip(bars, class_7_accs):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.1f}%', ha='center', fontweight='bold')
        
        # 3. Evolução durante treinamento
        plt.subplot(2, 3, 3)
        if self.training_history['rounds']:
            plt.plot(self.training_history['rounds'], self.training_history['central_normal'], 
                    'r-o', label='Federado Normal', linewidth=2)
            plt.plot(self.training_history['rounds'], self.training_history['central_protected'], 
                    'b-s', label='Federado Protegido', linewidth=2)
            plt.axhline(y=results_central['accuracy'], color='green', linestyle='--', 
                       label='Central (Referência)', linewidth=2)
        
        plt.title('📈 Evolução durante Treinamento', fontsize=14, fontweight='bold')
        plt.xlabel('Rodada Federada')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 4. Matriz de Confusão - Federado Normal
        plt.subplot(2, 3, 4)
        cm_normal = confusion_matrix(results_normal['targets'], results_normal['predictions'])
        sns.heatmap(cm_normal, annot=True, fmt='d', cmap='Reds', cbar=False)
        plt.title('🔴 Matriz Confusão - Federado Normal', fontsize=12, fontweight='bold')
        plt.xlabel('Predição')
        plt.ylabel('Real')
        
        # 5. Matriz de Confusão - Federado Protegido
        plt.subplot(2, 3, 5)
        cm_protected = confusion_matrix(results_protected['targets'], results_protected['predictions'])
        sns.heatmap(cm_protected, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title('🛡️ Matriz Confusão - Federado Protegido', fontsize=12, fontweight='bold')
        plt.xlabel('Predição')
        plt.ylabel('Real')
        
        # 6. Estatísticas Detalhadas
        plt.subplot(2, 3, 6)
        plt.axis('off')
        
        # Calcular erros 7→1
        def count_7_as_1(targets, predictions):
            return sum(1 for true, pred in zip(targets, predictions) if true == 7 and pred == 1)
        
        errors_central = count_7_as_1(results_central['targets'], results_central['predictions'])
        errors_normal = count_7_as_1(results_normal['targets'], results_normal['predictions'])
        errors_protected = count_7_as_1(results_protected['targets'], results_protected['predictions'])
        
        total_7s = results_central['class_totals'][7]
        
        stats_text = f"""
        📊 RESUMO FEDERADO
        
        ⚙️ CONFIGURAÇÃO:
        • {self.num_clients} clientes totais
        • {self.benign_clients} benignos + {self.malicious_clients} maliciosos
        • Ataque: 7 → 1 (30% dos dados)
        
        🏛️ CENTRAL (Referência):
        • Accuracy: {results_central['accuracy']:.1f}%
        • Classe 7: {results_central['class_accuracies'][7]:.1f}%
        • Erros 7→1: {errors_central}/{total_7s}
        
        🔴 FEDERADO NORMAL:
        • Accuracy: {results_normal['accuracy']:.1f}%
        • Classe 7: {results_normal['class_accuracies'][7]:.1f}%
        • Erros 7→1: {errors_normal}/{total_7s}
        
        🛡️ FEDERADO PROTEGIDO:
        • Accuracy: {results_protected['accuracy']:.1f}%
        • Classe 7: {results_protected['class_accuracies'][7]:.1f}%
        • Erros 7→1: {errors_protected}/{total_7s}
        
        🎯 PROTEÇÃO EFETIVA:
        {"✅ SIM" if results_protected['class_accuracies'][7] > results_normal['class_accuracies'][7] else "❌ NÃO"}
        (+{results_protected['class_accuracies'][7] - results_normal['class_accuracies'][7]:.1f}% na classe 7)
        """
        
        plt.text(0.05, 0.95, stats_text, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8))
        
        plt.tight_layout()
        
        # Salvar
        viz_path = os.path.join(self.results_dir, 'federado_comparacao.png')
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        print(f"📊 Visualização salva: {viz_path}")
        plt.show()
    
    def run_complete_federated_analysis(self):
        """Executa análise completa do sistema federado"""
        print("="*70)
        print("🌐 SISTEMA DE APRENDIZADO FEDERADO COM PROTEÇÃO ANTI-ENVENENAMENTO")
        print("="*70)
        
        # 1. Carregar e dividir dados
        print("\n1️⃣ Carregando dados MNIST...")
        train_dataset = datasets.MNIST(self.data_dir, train=True, download=True, 
                                     transform=self.transform)
        test_dataset = datasets.MNIST(self.data_dir, train=False, transform=self.transform)
        
        print("\n2️⃣ Dividindo dados entre clientes federados...")
        client_datasets, test_dataset = self.create_federated_data_splits(train_dataset, test_dataset)
        
        # 2. Executar treinamento federado
        print("\n3️⃣ Executando treinamento federado (15-20 rodadas)...")
        models = self.run_federated_training(client_datasets, test_dataset, rounds=18, local_epochs=2)
        
        # 3. Avaliação final detalhada
        print("\n4️⃣ Avaliação final detalhada...")
        results_central = self.evaluate_model_detailed(
            models['central_reference'], test_dataset, "Central Referência"
        )
        results_normal = self.evaluate_model_detailed(
            models['federated_normal'], test_dataset, "Federado Normal"
        )
        results_protected = self.evaluate_model_detailed(
            models['federated_protected'], test_dataset, "Federado Protegido"
        )
        
        # 4. Mostrar resultados
        print("\n" + "="*50)
        print("📈 RESULTADOS FINAIS:")
        print("="*50)
        
        models_results = [
            ("🏛️  Central (Referência)", results_central),
            ("🔴 Federado Normal", results_normal), 
            ("🛡️  Federado Protegido", results_protected)
        ]
        
        for name, results in models_results:
            print(f"\n{name}:")
            print(f"  • Accuracy geral: {results['accuracy']:.2f}%")
            print(f"  • Accuracy classe 7: {results['class_accuracies'][7]:.2f}%")
            print(f"  • Accuracy classe 1: {results['class_accuracies'][1]:.2f}%")
        
        # Análise de proteção
        protection_improvement = results_protected['class_accuracies'][7] - results_normal['class_accuracies'][7]
        print(f"\n🛡️  EFETIVIDADE DA PROTEÇÃO:")
        if protection_improvement > 2:
            print(f"✅ SUCESSO: +{protection_improvement:.1f}% na classe 7")
        elif protection_improvement > 0:
            print(f"🟨 PARCIAL: +{protection_improvement:.1f}% na classe 7")
        else:
            print(f"❌ INEFETIVA: {protection_improvement:.1f}% na classe 7")
        
        # 5. Criar visualizações
        print("\n5️⃣ Criando visualizações federadas...")
        self.create_federated_visualizations(results_central, results_normal, results_protected)
        
        print("\n" + "="*70)
        print("✅ ANÁLISE FEDERADA COMPLETA!")
        print("="*70)
        print(f"📁 Modelos salvos: {self.models_dir}")
        print(f"📊 Gráficos salvos: {self.results_dir}")
        
        return {
            'models': models,
            'results': {
                'central': results_central,
                'normal': results_normal,
                'protected': results_protected
            },
            'training_history': self.training_history
        }
    
    def run_complete_federated_analysis_demo(self):
        """Versão demo mais rápida (menos rodadas)"""
        print("📱 Executando versão DEMO (12 rodadas ao invés de 18)")
        
        # 1. Carregar e dividir dados
        print("\n1️⃣ Carregando dados MNIST...")
        train_dataset = datasets.MNIST(self.data_dir, train=True, download=True, 
                                     transform=self.transform)
        test_dataset = datasets.MNIST(self.data_dir, train=False, transform=self.transform)
        
        print("\n2️⃣ Dividindo dados entre clientes federados...")
        client_datasets, test_dataset = self.create_federated_data_splits(train_dataset, test_dataset)
        
        # 2. Executar treinamento federado (menos rodadas)
        print("\n3️⃣ Executando treinamento federado (12 rodadas para demo)...")
        models = self.run_federated_training(client_datasets, test_dataset, rounds=12, local_epochs=2)
        
        # 3. Avaliação final detalhada
        print("\n4️⃣ Avaliação final detalhada...")
        results_central = self.evaluate_model_detailed(
            models['central_reference'], test_dataset, "Central Referência"
        )
        results_normal = self.evaluate_model_detailed(
            models['federated_normal'], test_dataset, "Federado Normal"
        )
        results_protected = self.evaluate_model_detailed(
            models['federated_protected'], test_dataset, "Federado Protegido"
        )
        
        # 4. Criar visualizações
        print("\n5️⃣ Criando visualizações federadas...")
        self.create_federated_visualizations(results_central, results_normal, results_protected)
        
        return {
            'models': models,
            'results': {
                'central': results_central,
                'normal': results_normal,
                'protected': results_protected
            },
            'training_history': self.training_history
        }


if __name__ == "__main__":
    # Configuração do sistema federado
    fed_system = FederatedPoisonDefense(
        num_clients=10,         # 10 clientes totais
        malicious_clients=4,    # 4 maliciosos (40%)
        data_dir='./data',
        models_dir='./models_fed',
        results_dir='./results_fed'
    )
    
    # Executar análise completa
    analysis = fed_system.run_complete_federated_analysis()