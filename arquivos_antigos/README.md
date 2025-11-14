# 📂 Arquivos Antigos / Alternativos

Esta pasta contém implementações anteriores e códigos alternativos que não são essenciais para o sistema federado principal.

## 📁 Conteúdo

### 🏠 **Sistema Centralizado** (Implementação Original)
- `poison_detection_system.py` - Sistema completo centralizado
- `analise_rapida.py` - Análise rápida centralizada  
- `demo_completo.py` - Demo completo centralizado

### 🛠️ **Utilitários Antigos**
- `utils.py` - Funções utilitárias da versão original
- `exceptions.py` - Classes de exceção customizadas
- `requirements.txt` - Dependências da versão original

### 🎨 **Visualização e Análise**
- `GradCAM.py` - Implementação do GradCAM
- `showCAM.py` - Visualização de CAM
- `showLime.py` - Visualização de LIME
- `extract_image.py` - Extração de imagens
- `model_mnist.py` - Script original de treinamento MNIST

### 📂 **Testes Experimentais**
- `teste_claude/` - Pasta com experimentos anteriores
  - `test_lime_poisoning.py` - Teste de envenenamento com LIME
  - `demo_lime_visual.py` - Demo visual do LIME
  - `utils.py` - Utilitários específicos dos testes
  - `modelNet.py` - Versão alternativa da rede
  - `README.md` - Documentação dos experimentos

## 🔄 **Por que foram movidos?**

Estes arquivos foram movidos para manter o projeto focado no **sistema federado principal**, que é o objetivo atual. Os arquivos antigos podem ser úteis para:

- **Referência**: Consultar implementações alternativas
- **Comparação**: Entender diferenças entre abordagens
- **Reutilização**: Adaptar códigos para novos experimentos
- **Aprendizado**: Estudar evolução do projeto

## 🚀 **Como usar arquivos antigos**

Se quiser executar o **sistema centralizado original**:

```bash
# Copiar arquivos necessários de volta
cp arquivos_antigos/poison_detection_system.py .
cp arquivos_antigos/analise_rapida.py .
cp arquivos_antigos/utils.py .

# Executar
python analise_rapida.py
```

## 📋 **Diferenças Principais**

| Aspecto | Sistema Antigo | Sistema Atual |
|---------|----------------|---------------|
| **Paradigma** | Centralizado | Federado |
| **Foco** | Modelos individuais | Agregação de clientes |
| **Proteção** | Filtragem de dados | Filtragem de atualizações |
| **Realismo** | Laboratório | Ambiente distribuído |
| **LIME** | Análise pós-treino | Análise durante agregação |

## ⚡ **Recomendação**

Para o **objetivo atual** (detecção de envenenamento federado), use apenas os arquivos na pasta raiz:
- `demo_federado.py` - Demo principal
- `federated_poison_defense.py` - Sistema completo
- `teste_sistema.py` - Verificação rápida

---

💡 **Nota**: Estes arquivos são mantidos para compatibilidade e referência, mas não são necessários para o funcionamento do sistema federado principal.