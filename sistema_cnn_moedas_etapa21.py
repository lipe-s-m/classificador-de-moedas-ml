
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms, models
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
from PIL import Image
import os

# ==================== CONFIGURAÇÕES GLOBAIS ====================

# Configuração do dispositivo (GPU ou CPU)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Utilizando dispositivo: {DEVICE}")

# Hiperparâmetros
BATCH_SIZE = 16
NUM_EPOCHS = 30
LEARNING_RATE = 0.001
IMAGE_SIZE = 224  # Tamanho padrão para modelos pré-treinados
NUM_CLASSES = 5  # Ajustar conforme seu dataset (ex: 5 centavos, 10, 25, 50, 1 real)

# Diretórios
DATA_DIR = 'dataset_moedas'  # Pasta com suas imagens de moedas
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'val')
TEST_DIR = os.path.join(DATA_DIR, 'test')
MODEL_SAVE_PATH = 'modelo_cnn_moedas.pth'


# ==================== CLASSE DATASET CUSTOMIZADA ====================

class CoinDataset(Dataset):
    """
    Dataset customizado para carregar imagens de moedas

    Estrutura esperada:
    dataset_moedas/
        train/
            classe_0/  (ex: moeda_5_centavos)
                img1.jpg
                img2.jpg
            classe_1/  (ex: moeda_10_centavos)
                img1.jpg
        val/
            ...
        test/
            ...
    """

    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): Diretório com as imagens organizadas por classe
            transform (callable, optional): Transformações a serem aplicadas nas imagens
        """
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted([d for d in os.listdir(root_dir) 
                              if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

        # Carrega todos os caminhos de imagens e seus labels
        self.samples = []
        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            class_idx = self.class_to_idx[class_name]

            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_dir, img_name)
                    self.samples.append((img_path, class_idx))

    def __len__(self):
        """Retorna o número total de amostras no dataset"""
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Retorna uma amostra (imagem, label) do dataset

        Args:
            idx (int): Índice da amostra

        Returns:
            tuple: (imagem_transformada, label)
        """
        img_path, label = self.samples[idx]

        # Carrega a imagem usando PIL
        image = Image.open(img_path).convert('RGB')

        # Aplica transformações se especificadas
        if self.transform:
            image = self.transform(image)

        return image, label


# ==================== DATA AUGMENTATION E TRANSFORMAÇÕES ====================

def get_data_transforms():
    """
    Define as transformações e data augmentation para treino e validação

    Data Augmentation no treino ajuda a:
    - Aumentar artificialmente o tamanho do dataset
    - Melhorar a generalização do modelo
    - Reduzir overfitting

    Returns:
        dict: Dicionário com transformações para 'train' e 'val'
    """

    # Transformações para o conjunto de TREINO (com augmentation)
    train_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(20),  # Rotação aleatória até 20 graus
        transforms.RandomHorizontalFlip(p=0.5),  # Flip horizontal com 50% de probabilidade
        transforms.RandomVerticalFlip(p=0.5),  # Flip vertical com 50% de probabilidade
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # Variação de cor
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Translação aleatória
        transforms.ToTensor(),  # Converte para tensor PyTorch
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # Normalização ImageNet
                           std=[0.229, 0.224, 0.225])
    ])

    # Transformações para VALIDAÇÃO e TESTE (sem augmentation)
    val_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    return {'train': train_transforms, 'val': val_transforms}


# ==================== MODELO CNN COM TRANSFER LEARNING ====================

class CoinClassifierCNN(nn.Module):
    """
    Modelo de Classificação de Moedas usando Transfer Learning

    Utiliza ResNet18 pré-treinado no ImageNet como backbone.
    A última camada fully-connected é substituída para classificar
    o número de classes de moedas do nosso dataset.
    """

    def __init__(self, num_classes, pretrained=True):
        """
        Args:
            num_classes (int): Número de classes (tipos de moedas)
            pretrained (bool): Se True, carrega pesos pré-treinados do ImageNet
        """
        super(CoinClassifierCNN, self).__init__()

        # Carrega ResNet18 pré-treinado
        self.model = models.resnet18(pretrained=pretrained)

        # Obtém o número de features da última camada FC
        num_features = self.model.fc.in_features

        # Substitui a última camada FC para nosso número de classes
        self.model.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),  # Dropout para reduzir overfitting
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        """Forward pass através da rede"""
        return self.model(x)


# ==================== FUNÇÕES DE TREINAMENTO E VALIDAÇÃO ====================

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """
    Treina o modelo por uma época

    Args:
        model: Modelo PyTorch
        dataloader: DataLoader com dados de treino
        criterion: Função de perda
        optimizer: Otimizador
        device: Dispositivo (CPU ou GPU)

    Returns:
        tuple: (perda_média, acurácia)
    """
    model.train()  # Coloca o modelo em modo de treino

    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    # Loop através dos batches
    for inputs, labels in tqdm(dataloader, desc="Treinando"):
        inputs = inputs.to(device)
        labels = labels.to(device)

        # Zera os gradientes
        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # Backward pass e otimização
        loss.backward()
        optimizer.step()

        # Estatísticas
        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)
        total_samples += inputs.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects.double() / total_samples

    return epoch_loss, epoch_acc.item()


def validate(model, dataloader, criterion, device):
    """
    Valida o modelo

    Args:
        model: Modelo PyTorch
        dataloader: DataLoader com dados de validação
        criterion: Função de perda
        device: Dispositivo (CPU ou GPU)

    Returns:
        tuple: (perda_média, acurácia)
    """
    model.eval()  # Coloca o modelo em modo de avaliação

    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    # Desabilita o cálculo de gradientes para economizar memória e computação
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Validando"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Estatísticas
            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects.double() / total_samples

    return epoch_loss, epoch_acc.item()


def train_model(model, train_loader, val_loader, criterion, optimizer, 
                num_epochs, device, save_path):
    """
    Loop de treinamento completo

    Args:
        model: Modelo PyTorch
        train_loader: DataLoader de treino
        val_loader: DataLoader de validação
        criterion: Função de perda
        optimizer: Otimizador
        num_epochs: Número de épocas
        device: Dispositivo (CPU ou GPU)
        save_path: Caminho para salvar o melhor modelo

    Returns:
        dict: Histórico de treino com perdas e acurácias
    """
    best_acc = 0.0
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }

    for epoch in range(num_epochs):
        print(f'\nÉpoca {epoch+1}/{num_epochs}')
        print('-' * 50)

        # Treina uma época
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Valida
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Salva no histórico
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f'Treino - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}')
        print(f'Val - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}')

        # Salva o melhor modelo
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f'✓ Modelo salvo com acurácia {val_acc:.4f}')

    print(f'\nMelhor acurácia de validação: {best_acc:.4f}')
    return history


# ==================== AVALIAÇÃO E MÉTRICAS ====================

def evaluate_model(model, test_loader, device, class_names):
    """
    Avalia o modelo no conjunto de teste e calcula métricas detalhadas

    Args:
        model: Modelo treinado
        test_loader: DataLoader de teste
        device: Dispositivo (CPU ou GPU)
        class_names: Lista com nomes das classes

    Returns:
        dict: Dicionário com métricas de avaliação
    """
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Avaliando"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Calcula métricas
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    # Matriz de confusão
    cm = confusion_matrix(all_labels, all_preds)

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }

    # Imprime resultados
    print('\n' + '='*60)
    print('RESULTADOS DA AVALIAÇÃO')
    print('='*60)
    print(f'Acurácia: {accuracy:.4f} ({accuracy*100:.2f}%)')
    print(f'Precisão: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1-Score: {f1:.4f}')

    # Plot da matriz de confusão
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Matriz de Confusão')
    plt.ylabel('Verdadeiro')
    plt.xlabel('Predito')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print('\n✓ Matriz de confusão salva em: confusion_matrix.png')

    return metrics


def plot_training_history(history):
    """
    Plota gráficos de perda e acurácia durante o treinamento

    Args:
        history (dict): Histórico de treino retornado por train_model()
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot de Loss
    ax1.plot(history['train_loss'], label='Treino', marker='o')
    ax1.plot(history['val_loss'], label='Validação', marker='s')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss durante o Treinamento')
    ax1.legend()
    ax1.grid(True)

    # Plot de Acurácia
    ax2.plot(history['train_acc'], label='Treino', marker='o')
    ax2.plot(history['val_acc'], label='Validação', marker='s')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Acurácia')
    ax2.set_title('Acurácia durante o Treinamento')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print('\n✓ Gráficos de treinamento salvos em: training_history.png')
    plt.show()


# ==================== INFERÊNCIA ====================

def predict_single_image(model, image_path, transform, device, class_names):
    """
    Realiza predição em uma única imagem

    Args:
        model: Modelo treinado
        image_path: Caminho para a imagem
        transform: Transformações a serem aplicadas
        device: Dispositivo (CPU ou GPU)
        class_names: Lista com nomes das classes

    Returns:
        tuple: (classe_predita, confiança)
    """
    model.eval()

    # Carrega e transforma a imagem
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)  # Adiciona dimensão do batch
    image_tensor = image_tensor.to(device)

    # Predição
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    predicted_class = class_names[predicted.item()]
    confidence_value = confidence.item()

    return predicted_class, confidence_value


def detect_and_count_coins(image_path, model, transform, device, class_names):
    """
    Detecta, conta e classifica moedas em uma imagem
    Combina método clássico (Etapa 1) para detecção com CNN para classificação

    Args:
        image_path: Caminho para a imagem
        model: Modelo CNN treinado
        transform: Transformações para o modelo
        device: Dispositivo (CPU ou GPU)
        class_names: Lista com nomes das classes

    Returns:
        dict: Resultados com contagem por classe
    """
    # Carrega a imagem
    image = cv2.imread(image_path)
    if image is None:
        print(f"Erro ao carregar imagem: {image_path}")
        return None

    # ==== ETAPA 1: Detecção usando método clássico (baseado na Etapa 1) ====
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Operações morfológicas
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    # Encontra contornos
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filtra contornos por área
    area_minima = 800
    coins_detected = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > area_minima:
            # Obtém bounding box
            x, y, w, h = cv2.boundingRect(contour)

            # Extrai ROI da moeda
            coin_roi = image[y:y+h, x:x+w]

            # ==== ETAPA 2: Classificação usando CNN ====
            # Converte para PIL Image
            coin_pil = Image.fromarray(cv2.cvtColor(coin_roi, cv2.COLOR_BGR2RGB))
            coin_tensor = transform(coin_pil).unsqueeze(0).to(device)

            # Predição
            model.eval()
            with torch.no_grad():
                outputs = model(coin_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

            predicted_class = class_names[predicted.item()]
            confidence_value = confidence.item()

            coins_detected.append({
                'bbox': (x, y, w, h),
                'class': predicted_class,
                'confidence': confidence_value
            })

            # Desenha resultado na imagem
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            label = f'{predicted_class}: {confidence_value:.2f}'
            cv2.putText(image, label, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Contagem por classe
    count_by_class = {}
    for coin in coins_detected:
        class_name = coin['class']
        count_by_class[class_name] = count_by_class.get(class_name, 0) + 1

    # Mostra resultado
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(f'Total de moedas detectadas: {len(coins_detected)}')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('resultado_deteccao.png', dpi=300, bbox_inches='tight')
    plt.show()

    return {
        'total_coins': len(coins_detected),
        'count_by_class': count_by_class,
        'detections': coins_detected
    }


# ==================== FUNÇÃO PRINCIPAL ====================

def main():
    """
    Função principal que executa o pipeline completo:
    1. Carrega os dados
    2. Cria o modelo
    3. Treina
    4. Avalia
    5. Salva resultados
    """

    print("="*60)
    print("SISTEMA DE CONTAGEM E CLASSIFICAÇÃO DE MOEDAS")
    print("Etapa 2: Deep Learning com CNN")
    print("="*60)

    # Verifica se os diretórios existem
    if not os.path.exists(TRAIN_DIR):
        print(f"\n⚠ ATENÇÃO: Diretório de treino não encontrado: {TRAIN_DIR}")
        print("\nEstrutura esperada:")
        print(f"{DATA_DIR}/")
        print("  train/")
        print("    classe_0/")
        print("      img1.jpg")
        print("    classe_1/")
        print("      img2.jpg")
        print("  val/")
        print("    ...")
        print("  test/")
        print("    ...")
        return

    # ========== 1. PREPARAÇÃO DOS DADOS ==========
    print("\n[1/5] Preparando dados...")

    # Obtém transformações
    data_transforms = get_data_transforms()

    # Cria datasets
    train_dataset = CoinDataset(TRAIN_DIR, transform=data_transforms['train'])
    val_dataset = CoinDataset(VAL_DIR, transform=data_transforms['val'])
    test_dataset = CoinDataset(TEST_DIR, transform=data_transforms['val'])

    # Cria dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                             shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                           shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, 
                            shuffle=False, num_workers=4)

    print(f"✓ Dados carregados:")
    print(f"  - Treino: {len(train_dataset)} imagens")
    print(f"  - Validação: {len(val_dataset)} imagens")
    print(f"  - Teste: {len(test_dataset)} imagens")
    print(f"  - Classes: {train_dataset.classes}")

    # ========== 2. CRIAÇÃO DO MODELO ==========
    print("\n[2/5] Criando modelo CNN...")

    model = CoinClassifierCNN(num_classes=len(train_dataset.classes), pretrained=True)
    model = model.to(DEVICE)

    # Função de perda e otimizador
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"✓ Modelo criado: ResNet18 com Transfer Learning")
    print(f"  - Parâmetros treináveis: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # ========== 3. TREINAMENTO ==========
    print("\n[3/5] Iniciando treinamento...")

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=NUM_EPOCHS,
        device=DEVICE,
        save_path=MODEL_SAVE_PATH
    )

    # Plota histórico de treinamento
    plot_training_history(history)

    # ========== 4. AVALIAÇÃO ==========
    print("\n[4/5] Avaliando modelo...")

    # Carrega o melhor modelo
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))

    # Avalia no conjunto de teste
    metrics = evaluate_model(model, test_loader, DEVICE, train_dataset.classes)

    # ========== 5. SALVA RESULTADOS ==========
    print("\n[5/5] Salvando resultados...")

    # Salva métricas em JSON
    results = {
        'num_classes': len(train_dataset.classes),
        'classes': train_dataset.classes,
        'hyperparameters': {
            'batch_size': BATCH_SIZE,
            'num_epochs': NUM_EPOCHS,
            'learning_rate': LEARNING_RATE,
            'image_size': IMAGE_SIZE
        },
        'metrics': {
            'accuracy': float(metrics['accuracy']),
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'f1_score': float(metrics['f1_score'])
        }
    }

    with open('resultados_modelo.json', 'w') as f:
        json.dump(results, f, indent=4)

    print("\n✓ Treinamento concluído!")
    print(f"✓ Modelo salvo em: {MODEL_SAVE_PATH}")
    print(f"✓ Resultados salvos em: resultados_modelo.json")

    # ========== EXEMPLO DE INFERÊNCIA ==========
    print("\n" + "="*60)
    print("EXEMPLO DE INFERÊNCIA")
    print("="*60)
    print("\nPara usar o modelo treinado em novas imagens:")
    print("\n1. Para classificar uma única moeda:")
    print("   predicted_class, confidence = predict_single_image(")
    print("       model, 'caminho/para/imagem.jpg',")
    print("       data_transforms['val'], DEVICE, train_dataset.classes)")
    print("\n2. Para detectar e contar moedas em uma imagem:")
    print("   results = detect_and_count_coins(")
    print("       'caminho/para/imagem.jpg', model,")
    print("       data_transforms['val'], DEVICE, train_dataset.classes)")


if __name__ == "__main__":
    main()
