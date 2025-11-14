# 🌐 Sistema de Detecção de Envenenamento Federado

## 📖 Visão Geral

Sistema de **aprendizado federado** com proteção contra envenenamento usando **LIME** para detectar e filtrar clientes maliciosos durante a agregação de modelos.

### 🎯 Cenário Simulado
- **Servidor Central**: Agrega modelos de múltiplos clientes
- **Clientes Benignos**: Enviam atualizações legítimas  
- **Clientes Maliciosos**: Enviam atualizações envenenadas (7→1, 100% dos 7s)
- **Proteção LIME**: Filtra atualizações suspeitas antes da agregação

## 🚀 Execução Rápida

### 1. Instalar Dependências
```bash
pip install -r requirements.txt
```

### 2. Teste Rápido (Verificar Sistema)
```bash
python teste_sistema.py
```
⏱️ **Tempo**: ~3-5 minutos

### 3. Demo Federado Principal
```bash
python demo_federado.py
```
⏱️ **Tempo**: ~20-25 minutos (CPU, 15-20 épocas como solicitado)

### 4. Análise Completa (Opcional)
```bash
python federated_poison_defense.py
```
⏱️ **Tempo**: ~25-35 minutos

## 📊 Resultados Esperados

| Modelo | Accuracy Geral | Accuracy Classe 7 | Status |
|--------|---------------|------------------|--------|
| **Central (Referência)** | ~98.5% | ~97.0% | ✅ Limpo |
| **Federado Normal** | ~95.0% | ~65.0% | ❌ Severamente Atacado |
| **Federado Protegido** | ~97.0% | ~85.0% | 🛡️ Protegido |

**🎯 Sucesso**: Proteção LIME melhora +20% na classe alvo (7)

## 📁 Arquivos Principais

```
PoisoningDedetect/
├── 🚀 demo_federado.py              # Demo principal (RECOMENDADO)
├── ⚡ teste_sistema.py             # Verificação rápida do sistema
├── 🔬 federated_poison_defense.py  # Sistema federado completo
├── 🏗️ modelNet.py                  # Arquitetura da rede neural CNN
├── 📋 requirements.txt             # Dependências do projeto
├── 📖 README.md                    # Este guia rápido
├── 📖 README_FEDERADO.md           # Documentação detalhada
├── � README_COMPLETO.md           # Documentação completa
├── �📂 arquivos_antigos/            # Códigos antigos/alternativos
│   ├── 🏠 poison_detection_system.py  # Sistema centralizado original
│   ├── 🚀 analise_rapida.py           # Análise rápida centralizada
│   ├── 🎯 demo_completo.py            # Demo completo centralizado
│   ├── 🛠️ utils.py                    # Utilitários antigos
│   ├── 🎨 GradCAM.py                  # Implementação GradCAM
│   └── 📂 teste_claude/               # Experimentos anteriores
└── 📂 result/                      # Imagens exemplo (pré-existentes)
```

## 🛡️ Como Funciona a Proteção

1. **Treinamento Local**: Cada cliente treina modelo local
2. **Análise LIME Dupla**: Servidor analisa explicações detectando:
   - 🔍 **Inconsistências**: Comportamento variável (envenenamento parcial)
   - 🔍 **Ausência de Padrões**: Falta total de ativações esperadas (envenenamento total)
3. **Detecção de Divergência**: Identifica clientes com comportamento suspeito
4. **Filtragem Adaptativa**: Remove atualizações de clientes maliciosos
5. **Agregação Protegida**: FedAvg apenas com clientes confiáveis

## 🔧 Configuração

O sistema está configurado para:
- **10 clientes** (6 benignos + 4 maliciosos = 40% maliciosos)
- **12-18 rodadas** de comunicação federada
- **15-20 épocas** de treinamento total (CPU)
- **Ataque**: 100% dos dígitos "7" rotulados como "1" nos clientes maliciosos

## 📈 Visualizações

O sistema gera automaticamente:
- 📊 Gráficos de comparação de accuracy
- 🎯 Foco na classe alvo (7)
- 📈 Evolução durante treinamento
- 🔴 Matrizes de confusão
- 📋 Estatísticas detalhadas

Arquivos salvos em: `results_fed/federado_comparacao.png`

## 💡 Dicas

- **Primeira execução**: Use `teste_sistema.py` para verificar se tudo funciona
- **Demo principal**: Execute `demo_federado.py` para ver resultados completos
- **Problemas**: Consulte `README_FEDERADO.md` para troubleshooting detalhado
- **Hardware**: Sistema otimizado para CPU (como solicitado)

---

**🎯 Objetivo**: Demonstrar proteção efetiva contra envenenamento em ambientes federados realistas usando LIME para análise de explicabilidade.