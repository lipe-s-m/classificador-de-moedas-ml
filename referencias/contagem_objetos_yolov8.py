# Sistema de Contagem de Objetos usando YOLOv8 (Deep Learning)
# Etapa 2: Implementação estado da arte com Machine Learning

import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from collections import Counter
import torch

def verificar_gpu():
    """Verifica se GPU está disponível para aceleração"""
    if torch.cuda.is_available():
        print(f"GPU disponível: {torch.cuda.get_device_name(0)}")
        return True
    else:
        print("GPU não disponível. Usando CPU.")
        return False

def treinar_yolov8(dataset_path, epochs=100, imgsz=640, modelo_base='yolov8n.pt'):
    """
    Treina o modelo YOLOv8 em um dataset customizado

    Args:
        dataset_path: Caminho para o dataset no formato YOLO
        epochs: Número de épocas de treinamento
        imgsz: Tamanho da imagem de entrada
        modelo_base: Modelo base pré-treinado
    """
    # Carrega modelo pré-treinado (Transfer Learning)
    model = YOLO(modelo_base)

    # Treina o modelo
    results = model.train(
        data=f'{dataset_path}/data.yaml',
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        device=0 if torch.cuda.is_available() else 'cpu',
        patience=50,
        save=True,
        pretrained=True,
        optimizer='AdamW',
        lr0=0.001,
        augment=True,  # Data Augmentation ativado
        mosaic=1.0,    # Augmentation por mosaic
        mixup=0.1,     # Augmentation por mixup
        flipud=0.5,    # Flip vertical
        fliplr=0.5,    # Flip horizontal
        hsv_h=0.015,   # Augmentation de matiz
        hsv_s=0.7,     # Augmentation de saturação
        hsv_v=0.4,     # Augmentation de valor
        degrees=10,    # Rotação
        translate=0.1, # Translação
        scale=0.5      # Escala
    )

    return model, results

def avaliar_modelo(model, test_dataset_path):
    """
    Avalia o modelo treinado no conjunto de teste

    Args:
        model: Modelo YOLOv8 treinado
        test_dataset_path: Caminho para o dataset de teste
    """
    metrics = model.val(data=f'{test_dataset_path}/data.yaml')

    print(f"\n=== Métricas de Avaliação ===")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p:.4f}")
    print(f"Recall: {metrics.box.r:.4f}")

    return metrics

def contar_objetos_yolov8(caminho_imagem, modelo_path='best.pt', conf_threshold=0.5):
    """
    Conta objetos usando YOLOv8 treinado

    Args:
        caminho_imagem: Caminho da imagem a ser processada
        modelo_path: Caminho do modelo treinado
        conf_threshold: Threshold de confiança para detecções

    Returns:
        Imagem com detecções, contagem por classe, detalhes
    """
    # Carrega o modelo treinado
    model = YOLO(modelo_path)

    # Realiza a inferência
    results = model(
        caminho_imagem,
        conf=conf_threshold,
        iou=0.45,
        device=0 if torch.cuda.is_available() else 'cpu'
    )

    # Processa os resultados
    result = results[0]

    # Conta objetos por classe
    classes_detectadas = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        cls_name = result.names[cls_id]
        classes_detectadas.append(cls_name)

    contagem = Counter(classes_detectadas)
    total_objetos = len(classes_detectadas)

    # Desenha as detecções na imagem
    imagem_anotada = result.plot()

    # Adiciona informação de contagem
    y_offset = 30
    for cls_name, count in contagem.items():
        texto = f"{cls_name}: {count}"
        cv2.putText(imagem_anotada, texto, (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        y_offset += 30

    texto_total = f"Total: {total_objetos}"
    cv2.putText(imagem_anotada, texto_total, (10, y_offset), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    return imagem_anotada, contagem, total_objetos

def comparar_com_classico(imagem_path, modelo_yolo, area_minima=500):
    """
    Compara resultados do método clássico com YOLOv8

    Args:
        imagem_path: Caminho da imagem
        modelo_yolo: Modelo YOLOv8
        area_minima: Área mínima para método clássico
    """
    # Método Clássico
    imagem = cv2.imread(imagem_path)
    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    imagem_blur = cv2.GaussianBlur(imagem_cinza, (7, 7), 0)
    _, imagem_binaria = cv2.threshold(imagem_blur, 0, 255, 
                                      cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3,3), np.uint8)
    imagem_binaria = cv2.morphologyEx(imagem_binaria, cv2.MORPH_OPEN, 
                                      kernel, iterations=2)
    contornos, _ = cv2.findContours(imagem_binaria, cv2.RETR_EXTERNAL, 
                                    cv2.CHAIN_APPROX_SIMPLE)
    contagem_classica = sum(1 for c in contornos if cv2.contourArea(c) > area_minima)

    # Método YOLOv8
    results = modelo_yolo(imagem_path)
    contagem_yolo = len(results[0].boxes)

    print(f"\n=== Comparação de Resultados ===")
    print(f"Método Clássico: {contagem_classica} objetos")
    print(f"YOLOv8 (Deep Learning): {contagem_yolo} objetos")
    print(f"Diferença: {abs(contagem_yolo - contagem_classica)} objetos")

    return contagem_classica, contagem_yolo

# Exemplo de uso principal
if __name__ == "__main__":
    # Verifica GPU
    verificar_gpu()

    # OPÇÃO 1: Treinar novo modelo (requer dataset anotado)
    # Descomente as linhas abaixo se você tem um dataset próprio
    # dataset_path = 'caminho/para/seu/dataset'
    # model, results = treinar_yolov8(dataset_path, epochs=100)
    # model.save('modelo_moedas_yolov8.pt')

    # OPÇÃO 2: Usar modelo pré-treinado (COCO dataset)
    # Para detecção geral de objetos
    modelo = YOLO('yolov8n.pt')  # nano model (mais rápido)
    # modelo = YOLO('yolov8s.pt')  # small model
    # modelo = YOLO('yolov8m.pt')  # medium model
    # modelo = YOLO('yolov8l.pt')  # large model (mais preciso)

    # OPÇÃO 3: Usar modelo fine-tuned para moedas
    # Se você treinou um modelo específico
    # modelo = YOLO('modelo_moedas_yolov8.pt')

    # Processar imagem
    caminho_imagem = 'moedas03.jpg'

    # Contar objetos
    imagem_resultado, contagem, total = contar_objetos_yolov8(
        caminho_imagem, 
        modelo_path='yolov8n.pt',
        conf_threshold=0.5
    )

    # Exibir resultados
    print(f"\n=== Resultados da Detecção ===")
    print(f"Total de objetos: {total}")
    print(f"Contagem por classe: {dict(contagem)}")

    # Visualizar
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(imagem_resultado, cv2.COLOR_BGR2RGB))
    plt.title('Detecção com YOLOv8')
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    # Comparar com método clássico
    # comparar_com_classico(caminho_imagem, modelo)
