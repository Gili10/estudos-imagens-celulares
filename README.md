# TCC — Estudo comparativo de CNNs para classificação de imagens de células sanguíneas

Projeto acadêmico de classificação de imagens celulares. Os scripts de pré-processamento definem as classes `celula_viva`, `celula_morta` e `contaminada`.

## Modelos presentes no código

- **CNN própria:** definida em `codigos/treinamento.py`.
- **VGG16:** definida em `vgg16.py`.

O script `codigos/avaliacao.py` lista e avalia esses dois modelos. O código disponível neste repositório não inclui uma implementação de ResNet50.

## Autoria

Alejandro Carvalho, Ângela Kretschmann, Giliard Gomes Martins e Gian Brustolin.

## Tecnologias

- Python 3
- TensorFlow / Keras
- NumPy
- OpenCV
- Matplotlib
- scikit-learn
- Seaborn

## Dados e execução

Os dados não estão incluídos no repositório. O pré-processamento espera imagens em `dados/imagens_originais/`, organizadas nas pastas `celula_viva`, `celula_morta` e `contaminada`. A partir da pasta `codigos`, os scripts usam essa pasta de dados para gerar os arquivos de treino e validação.

As dependências estão listadas em [`requirements.txt`](./requirements.txt). Para preparar os dados e executar o fluxo da CNN própria:

```bash
cd codigos
python preprocessamento.py
python treinamento.py
python avaliacao.py
```

O script `vgg16.py` usa uma estrutura de dados própria, com pastas `train` e `val` sob `../dados`, relativas à pasta de execução. Os dados de entrada não estão incluídos no repositório. Os gráficos versionados permanecem disponíveis nos arquivos do projeto; este README não atribui a eles métricas específicas.
