# Contagem e classificação de moedas com OpenCV e ResNet18

Projeto acadêmico em preparação para portfólio. Este repositório reúne o código existente e os materiais relacionados para continuar o desenvolvimento em outra máquina.

## Meus objetivos e forma de estudo

Quero retomar um trabalho acadêmico realizado em 2025 e entender o que foi feito. Na época, minha compreensão de ML ainda era inicial; hoje o objetivo é reconstruir os experimentos, corrigir o código e conseguir explicar os dados, as escolhas e as limitações.

- Estudar processamento de imagens com OpenCV, classificação supervisionada, CNNs e transfer learning com ResNet18.
- Preparar uma aplicação demonstrável para portfólio, com resultados reais e reproduzíveis.
- Documentar hipóteses, correções e comparações entre abordagens.
- Trabalhar incrementalmente: eu tento pequenos blocos, executo e interpreto; a IA ajuda com explicações e revisão. O uso de IA no código não substitui compreender a solução.

Antes de cada etapa, explicar objetivo, conceitos e critério de conclusão; depois, registrar resultados e limitações. A revisão da documentação não equivale a um treinamento validado.

## Como o projeto funciona

```text
Foto -> escala de cinza -> suavização -> binarização -> morfologia
     -> contornos e filtro por área -> recortes de moedas
     -> ResNet18 classifica cada recorte -> classes e contagens
```

A localização das moedas é feita pelo OpenCV. A CNN classifica cada recorte entregue pelo detector. Uma falha de segmentação, como duas moedas agrupadas em um contorno, pode comprometer o sistema inteiro. Detecção, contagem e classificação precisam de avaliações separadas.

## Estado atual

- Os scripts foram preservados sem alterações funcionais.
- A CNN utiliza uma ResNet18 pré-treinada e adapta a camada final para classificar moedas. A localização e contagem usam segmentação e contornos do OpenCV.
- O treinamento completo não foi executado nem validado durante a organização deste repositório. Não há métricas verificadas ou checkpoint PyTorch incluído.
- As imagens em `exemplos/` são exemplos de cenas, não um conjunto de classificação separado em treino, validação e teste.
- O diretório `dataset_moedas/` esperado pelo script principal não foi localizado nos locais examinados. Será necessário recuperá-lo ou preparar um conjunto adequado.

## Arquivos

| Caminho | Conteúdo |
| --- | --- |
| `sistema_cnn_moedas_etapa21.py` | Versão principal analisada: dados, treino, validação, avaliação e inferência |
| `referencias/sistema_cnn_moedas_etapa2.py` | Outra versão original, preservada para comparação; usa `teste` como diretório de dados |
| `referencias/contagem_classica.py` | Contagem por limiarização de Otsu, morfologia e contornos |
| `referencias/contagem_objetos_yolov8.py` | Alternativa com YOLOv8; o exemplo usa pesos genéricos, sem ajuste para moedas |
| `referencias/keras/` | Modelo Keras encontrado e rótulos de 1 real, 50 centavos e 25 centavos; material separado, não compatível diretamente com a CNN PyTorch |
| `referencias/documentos/` | Apresentação e relatório comparativo de 2025; evidências históricas a conferir, não métricas reproduzidas nesta retomada |
| `exemplos/` | Fotografias relacionadas ao projeto original de contagem |
| `CONTINUAR.md` | Contexto e próximas tarefas |

## Onde parei — retomada em 25/11/2026

1. Revisei o script e recuperei dois PDFs do trabalho antigo. A ideia original foi reconstruída: contagem clássica e classificação dos recortes com uma CNN.
2. Foram identificadas correções no código e inconsistências entre a implementação e os documentos; o inventário detalhado está em `CONTINUAR.md`.
3. Ainda falta obter um dataset adequado e preparar o primeiro notebook de estudo. As fotos antigas podem servir como exemplos, mas sua adequação como base de treinamento ainda precisa ser avaliada.
4. O candidato principal é o [Brazilian Coin Detection Dataset](https://ieee-dataport.org/open-access/brazilian-coin-detection-dataset), de Luis Moneda, David Yonekura e Elloá Guedes, DOI [10.21227/kj4c-y809](https://doi.org/10.21227/kj4c-y809). A página descreve classes de 5, 10, 25, 50 e 100 centavos e anotações em LabelMe e COCO.
5. **Próxima tarefa concreta:** baixar o pacote `classification dataset` no IEEE DataPort e registrar a pasta local. A documentação consultada informa 3.056 imagens e aproximadamente 156 MB; essas contagens serão conferidas após o download. A página informa acesso mediante login gratuito.

O primeiro notebook deverá apenas listar arquivos, entender os rótulos, contar imagens por classe e exibir exemplos. Depois serão planejadas a divisão dos dados e as etapas de processamento e treinamento.

O conjunto ampliado da mesma fonte inclui as imagens de classificação; é necessário evitar reutilizar as mesmas fotos entre treino, validação e teste. Documentar a licença e a versão efetivamente baixada antes de redistribuir dados.

## Continuar em outra máquina

É necessário acesso à conta autorizada para este repositório privado.

```bash
git clone https://github.com/lipe-s-m/estudos-ml-moedas.git
cd estudos-ml-moedas
python -m venv .venv
```

Ative o ambiente:

```powershell
# Windows / PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

As dependências são iniciais, sem versões fixadas: o ambiente completo ainda precisa ser validado. Para GPU, instale uma combinação de PyTorch e torchvision compatível com o equipamento. YOLOv8 é opcional (`python -m pip install ultralytics`); o modelo Keras não faz parte deste ambiente inicial.

Antes de executar o treinamento, organize os dados assim, com as mesmas classes nos três conjuntos:

```text
dataset_moedas/
  train/<classe>/*.jpg
  val/<classe>/*.jpg
  test/<classe>/*.jpg
```

Depois das verificações descritas em `CONTINUAR.md`:

```bash
python sistema_cnn_moedas_etapa21.py
```

O script pode baixar os pesos iniciais da ResNet18. Os exemplos de inferência são impressos ao final; a contagem de uma cena não é executada automaticamente pelo fluxo principal. Os scripts em `referencias/` usam caminhos relativos que devem ser adaptados para `exemplos/`.

## Dados e resultados

A origem e a licença das fotografias e dos dados precisam ser documentadas antes de tornar o projeto público. Resultados só devem ser apresentados depois de executar e registrar experimentos reais. Pesos, ambientes virtuais e conjuntos completos de dados são ignorados por padrão; o pequeno modelo Keras original foi incluído explicitamente como referência.

## Repositórios de estudo

Este é um repositório novo e independente, organizado para a retomada em 25/11/2026. Ele preserva os materiais legados como referência e não altera o repositório anterior.

O estudo de recomendação musical fica separado em [estudos-ml-musica](https://github.com/lipe-s-m/estudos-ml-musica), com seus próprios notebooks, dependências e próximos passos.
