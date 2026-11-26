# Contexto para continuar

## Objetivo

Preparar o projeto acadêmico de contagem e classificação de moedas para portfólio. A versão principal selecionada é `sistema_cnn_moedas_etapa21.py`.

## Contexto de estudo

Sou desenvolvedor e consigo ler Python, mas estou aprendendo ML e recuperando a sintaxe. Tenho contato anterior com estatística, cálculo e álgebra; os conceitos devem ser retomados quando necessários. Quero participar da implementação, testar pequenos blocos e aprender a explicar o que foi feito, com orientação e revisão da IA.

O projeto de moedas foi realizado em 2025 e parte do planejamento não é mais lembrada. Os materiais originais devem permanecer como referência histórica. Evitar reconstruir todo o projeto de uma vez ou assumir que os resultados antigos já foram confirmados.

## Próxima sessão: conhecer o novo dataset

1. Acessar https://ieee-dataport.org/open-access/brazilian-coin-detection-dataset e obter primeiro o pacote de classificação (a documentação informa 3.056 imagens, aproximadamente 156 MB).
2. Guardar os dados localmente, fora do Git; registrar fonte, versão, licença e hash do arquivo baixado.
3. Inspecionar a estrutura real antes de converter pastas ou presumir o formato dos rótulos. O dataset fornece anotações LabelMe e COCO.
4. Criar um notebook de estudo para listar imagens/anotações, conferir pares, contar exemplos por classe e exibir amostras. As cinco classes previstas são 5, 10, 25, 50 e 100 centavos.
5. Investigar duplicatas, fotos relacionadas e a divisão por origem antes de separar treino/validação/teste. O conjunto ampliado inclui fotos do conjunto de classificação.
6. Em seguida, estudar o processamento clássico com uma imagem e cada saída intermediária. Só avançar para treinamento depois de verificar o carregamento e os rótulos.

Links de origem: dataset original em https://www.kaggle.com/datasets/lgmoneda/br-coins e versão anotada DOI https://doi.org/10.21227/kj4c-y809. O download e a inspeção das novas imagens ainda não foram realizados nesta retomada.

## O que os PDFs ajudam a recuperar — e o que diverge

Os arquivos em `referencias/documentos/` descrevem a etapa clássica de contagem, a classificação dos recortes com ResNet18 e a comparação entre as versões. A leitura foi comparada ao script; o treinamento não foi reexecutado.

- O relatório afirma congelamento das camadas anteriores da ResNet18, mas a versão principal do script mantém todos os parâmetros treináveis e passa todos ao Adam. É preciso identificar qual código gerou os resultados históricos.
- A contagem aparece como aproximadamente 70%, 95% e 96,8% em diferentes trechos, sem um protocolo consistente que demonstre a melhoria, embora o detector seja descrito como mantido.
- O print de avaliação na apresentação informa precisão de 96,40%; a tabela do relatório registra 95,88%. A acurácia de 95,92% é um resultado histórico relatado e ainda não reproduzido.
- As curvas exibem oscilações relevantes na validação. As conclusões sobre estabilidade, generalização e ausência de vieses precisam ser revistas com os dados e registros dos experimentos.
- Recuperar origem das imagens, número de exemplos por classe, divisão dos conjuntos, pesos e logs antes de atribuir os números a um experimento verificável.

Para a nova versão, avaliar classificação por classe, contagem por cena e qualidade de localização separadamente. Não tratar a acurácia do classificador como medida de desempenho do detector.

## Correções prioritárias ainda não implementadas

1. Compartilhar o mapeamento `class_to_idx` do treino com validação e teste; hoje cada conjunto enumera suas pastas independentemente. Validar classes desconhecidas ou ausentes.
2. Garantir o salvamento do primeiro checkpoint: `best_acc = 0.0` e a comparação estrita `>` não salvam nada caso todas as acurácias sejam zero.
3. Validar a existência das três pastas, imagens válidas e conjuntos não vazios antes de criar os loaders.
4. Separar a imagem original da imagem anotada em `detect_and_count_coins`: hoje os recortes seguintes são extraídos da mesma imagem que recebe retângulos e textos.
5. Salvar junto aos pesos o mapeamento de classes e a configuração de pré-processamento; permitir inferência sem repetir o treinamento.
6. Configurar sementes e registrar versões, divisão dos dados, parâmetros e ambiente do experimento.

## Experimentos necessários

- Recuperar ou preparar os dados de classificação; não assumir que as imagens de cenas já são recortes rotulados.
- Evitar que fotos da mesma moeda/cena, duplicatas ou versões aumentadas atravessem treino e teste.
- Executar o treinamento, avaliar no teste reservado e registrar métricas por classe, matriz de confusão e curvas de treino/validação.
- Avaliar separadamente a contagem de moedas na cena completa, usando contagens reais como referência. A avaliação de classificação atual não mede a qualidade da detecção.
- Mostrar exemplos de acertos e erros, incluindo moedas encostadas, sobrepostas e fundos diferentes.

## Notebook planejado

Criar um notebook que importe funções de módulos Python, com problema, dados, divisão, arquitetura, treinamento, resultados e limitações. Ele ainda não foi criado. Evitar apenas transportar todo o script para uma única célula.

## Alternativa YOLO

O script de referência executa `yolov8n.pt` genérico. É necessário um detector treinado para moedas antes de usar seus resultados como solução do problema. A função de avaliação também precisa selecionar explicitamente o conjunto de teste e revisar a formatação das métricas por classe.

## Verificação desta transferência

Os arquivos Python passaram por análise de sintaxe, sem importar bibliotecas nem executar treinamento. Dependências, precisão, inferência e treinamento ainda não foram validados. Os originais permaneceram intactos.
