import cv2
import numpy as np
import argparse

def contar_objetos_otimizado(caminho_imagem, area_minima=500):
    imagem = cv2.imread(caminho_imagem)
    if imagem is None:
        print(f"Erro: não foi possível carregar a imagem em {caminho_imagem}")
        return None, 0, None

    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    imagem_blur = cv2.GaussianBlur(imagem_cinza, (7, 7), 0)
    
    _, imagem_binaria = cv2.threshold(imagem_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3,3), np.uint8)
    imagem_binaria = cv2.morphologyEx(imagem_binaria, cv2.MORPH_OPEN, kernel, iterations=2)
    
    contornos, _ = cv2.findContours(imagem_binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    altura, largura = imagem_binaria.shape
    contornos_filtrados = []

    for c in contornos:
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        toca_borda = (
            x == 0 or y == 0 or x + w == largura or y + h == altura
        )

        if area > area_minima and not toca_borda:
            contornos_filtrados.append(c)

    numero_de_objetos = len(contornos_filtrados)
    imagem_resultado = imagem.copy()
    cv2.drawContours(imagem_resultado, contornos_filtrados, -1, (0, 255, 0), 3)

    texto = f"Objetos contados: {numero_de_objetos}"
    cv2.putText(imagem_resultado, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return imagem_resultado, numero_de_objetos, imagem_binaria

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Conta moedas em uma foto.")
    parser.add_argument("imagem", help="Caminho para a foto")
    parser.add_argument("--area-minima", type=int, default=800)
    parser.add_argument("--saida", default="resultado_deteccao.png")
    parser.add_argument("--mascara", help="Caminho para salvar a máscara, se quiser")
    args = parser.parse_args()

    anotada, contagem, mascara = contar_objetos_otimizado(
        args.imagem, area_minima=args.area_minima
    )

    if anotada is None:
        parser.error(f"Não foi possível abrir a imagem: {args.imagem}")

    if not cv2.imwrite(args.saida, anotada):
        parser.error(f"Não foi possível salvar: {args.saida}")

    if args.mascara and not cv2.imwrite(args.mascara, mascara):
        parser.error(f"Não foi possível salvar: {args.mascara}")

    print(f"Contagem estimada: {contagem}")
    print(f"Imagem anotada: {args.saida}")
