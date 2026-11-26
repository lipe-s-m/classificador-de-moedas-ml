import cv2
import numpy as np
import matplotlib.pyplot as plt

def contar_objetos_otimizado(caminho_imagem, area_minima=500):
    imagem = cv2.imread(caminho_imagem)
    if imagem is None:
        print(f"Erro: não foi possível carregar a imagem em {caminho_imagem}")
        return None, 0

    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    imagem_blur = cv2.GaussianBlur(imagem_cinza, (7, 7), 0)
    
    _, imagem_binaria = cv2.threshold(imagem_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3,3), np.uint8)
    imagem_binaria = cv2.morphologyEx(imagem_binaria, cv2.MORPH_OPEN, kernel, iterations=2)
    
    contornos, _ = cv2.findContours(imagem_binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos_filtrados = []
    for c in contornos:
        area = cv2.contourArea(c)
        
        if area > area_minima:
            contornos_filtrados.append(c)

    numero_de_objetos = len(contornos_filtrados)
    imagem_resultado = imagem.copy()
    cv2.drawContours(imagem_resultado, contornos_filtrados, -1, (0, 255, 0), 3)

    texto = f"Objetos contados: {numero_de_objetos}"
    cv2.putText(imagem_resultado, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return imagem_resultado, numero_de_objetos, imagem_binaria
if __name__ == "__main__":
    caminho_da_sua_imagem = 'moedas.jpg' 

    AREA_MINIMA_PARA_DETECCAO = 800 

    imagem_final, contagem, img_binaria = contar_objetos_otimizado(
        caminho_da_sua_imagem, 
        area_minima=AREA_MINIMA_PARA_DETECCAO
    )

    if imagem_final is not None:
        print(f"O número de objetos encontrados foi: {contagem}")

        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.title('Imagem Binarizada e Limpa')
        plt.imshow(img_binaria, cmap='gray')
        plt.axis('off')
        plt.subplot(1, 2, 2)
        plt.title('Resultado Final com Contornos Filtrados')
        plt.imshow(cv2.cvtColor(imagem_final, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.tight_layout()
        plt.show()