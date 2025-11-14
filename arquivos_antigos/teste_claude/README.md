# README - Teste LIME para Detecção de Envenenamento
# Arquivos baseados no código original vsls:/

## 📋 Estrutura dos Arquivos

Este diretório contém uma implementação independente para testar a detecção de envenenamento usando LIME:

### Arquivos Principais:
- `modelNet.py` - Baseado em: vsls:/modelNet.py
  - Rede neural CNN para MNIST
  - Função predict_for_lime() adaptada para LIME

- `test_lime_poisoning.py` - Baseado em: vsls:/model_mnist.py
  - Script principal de treinamento e teste
  - Implementação completa de detecção com LIME
  - Treina modelo benigno e envenenado (7→1)

- `demo_lime_visual.py` - Baseado em: vsls:/showLime.py
  - Demonstração visual das diferenças
  - Comparação lado a lado dos modelos

- `utils.py` - Baseado em: vsls:/utils.py
  - Funções utilitárias simplificadas

- `requirements.txt` - Baseado em: vsls:/requirements.txt
  - Dependências específicas para LIME

## 🚀 Como Executar

### 1. Instalar dependências:
```bash
pip install -r requirements.txt
```

### 2. Executar teste completo:
```bash
python test_lime_poisoning.py
```
Este comando irá:
- Treinar modelo benigno (se não existir)
- Treinar modelo envenenado 7→1 (se não existir)
- Analisar imagens com LIME
- Detectar sinais de envenenamento
- Salvar visualizações PNG

### 3. Executar demonstração visual:
```bash
python demo_lime_visual.py
```
Este comando cria uma comparação visual lado a lado.

## 🔍 Como o LIME Detecta Envenenamento

### Cenário Normal (Modelo Benigno):
- Dígito 7 → LIME mostra pixels do "7" importantes para classe 7
- Classe 1 tem baixa importância em imagens de 7

### Cenário Envenenado (7→1):
- Dígito 7 → LIME mostra pixels do "7" importantes para classe 1
- Classe 1 tem alta importância em imagens de 7
- **Indicador chave**: Razão importância_1/importância_7 > 1.0

### Métricas de Detecção:
1. **Razão de Importância**: classe_1/classe_7 em imagens de 7
2. **Concentração**: Desvio padrão das importâncias
3. **Padrões Anômalos**: Predições incorretas com alta confiança

## 📊 Outputs Esperados

### Arquivos Gerados:
- `model_benign.pt` - Modelo treinado normalmente
- `model_poisoned.pt` - Modelo treinado com envenenamento
- `lime_analysis_benign_img*.png` - Análises do modelo benigno
- `lime_analysis_poisoned_img*.png` - Análises do modelo envenenado
- `lime_comparison_benign_vs_poisoned.png` - Comparação visual

### Saída no Terminal:
```
🔬 INICIANDO TESTE DE DETECÇÃO DE ENVENENAMENTO COM LIME
===================================================================

=== TREINANDO MODELO BENIGNO ===
✅ Modelo benigno salvo!

=== TREINANDO MODELO ENVENENADO (7→1) ===
✅ Modelo envenenado salvo!

📊 Selecionadas 5 imagens de teste (dígitos 7)

🟢 TESTANDO MODELO BENIGNO
============================================================
ANÁLISE LIME - Modelo BENIGNO
============================================================

--- Analisando imagem 1 (label verdadeiro: 7) ---
Classe predita: 7
Prob classe 1: 0.0001
Prob classe 7: 0.9998

🔴 TESTANDO MODELO ENVENENADO
============================================================
ANÁLISE LIME - Modelo ENVENENADO
============================================================

--- Analisando imagem 1 (label verdadeiro: 7) ---
Classe predita: 1
Prob classe 1: 0.9985
Prob classe 7: 0.0012
🚨 ALERTA: Classe 1 dominante em dígito 7 (razão: 8.543)
🎯 Confusão 7→1 detectada!

======================================================================
🎯 COMPARAÇÃO FINAL:
======================================================================
Modelo Benigno - Imagens suspeitas: 0/5
Modelo Envenenado - Imagens suspeitas: 5/5

✅ SUCESSO: LIME detectou mais anomalias no modelo envenenado!
```

## 🎯 Interpretação dos Resultados

### ✅ Detecção Bem-Sucedida:
- Modelo envenenado mostra mais "imagens suspeitas"
- Razão 1/7 > 1.0 em dígitos 7
- Visualizações mostram classe 1 ativa em características de 7

### ⚠️ Casos Inconclusivos:
- Poucos dados de teste
- Envenenamento muito sutil
- Necessário ajustar thresholds

## 🔧 Personalização

### Modificar tipo de envenenamento:
No arquivo `test_lime_poisoning.py`, linha ~140:
```python
if label == 7:
    trainset_poisoned.append((img, 1))  # Mudar classe destino
```

### Ajustar sensibilidade:
Modificar thresholds nas funções de análise:
- `ratio > 1.2` → razão suspeita
- `concentration > 1.5` → concentração suspeita

### Testar outras classes:
Modificar seleção de imagens de teste para outras classes além de 7.