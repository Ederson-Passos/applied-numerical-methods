# Métodos Numéricos Aplicados
## Equações Bidimensionais de Águas Rasas Semi-Implícitas — Casulli (1990)

**Idioma / Language:** [English](README.md) | **Português (Brasil)**  
**Site Científico Interativo:** [Português (`/pt-BR/`)](https://ederson-passos.github.io/applied-numerical-methods/pt-BR/) · [English (`/en/`)](https://ederson-passos.github.io/applied-numerical-methods/en/)  
**Manuscritos (PDF):** [Português (Brasil)](docs/manuscript/pt-BR/main.pdf) · [English](docs/manuscript/en/main.pdf)  
**Notebooks:** [`implementation.pt-BR.ipynb`](docs/computational_work/scripts/implementation.pt-BR.ipynb) · [`implementation.en.ipynb`](docs/computational_work/scripts/implementation.en.ipynb) · **Canônico:** [`implementation.ipynb`](docs/computational_work/scripts/implementation.ipynb)  
**Apresentação do Seminário (somente em português):** [`apresentacao_casulli_1990.html`](docs/computational_work/apresentacao_casulli_1990.html)

**Autor:** Éderson Passos Silva  
**Instituição:** Universidade Federal do Rio Grande do Sul (UFRGS)  
**Programa de Pós-Graduação:** Programa de Pós-Graduação em Matemática Aplicada (PPGMap)  
**Disciplina:** Métodos Numéricos Aplicados  

Este repositório documenta a implementação computacional, verificação algébrica, análise espectral, *benchmark* de solucionadores iterativos e auditoria metodológica da formulação semi-implícita em diferenças finitas de Casulli (1990) para as equações bidimensionais de águas rasas (2D SWE). Construído a partir dos primeiros princípios em NumPy (`float64`) sem recorrer a solucionadores de álgebra linear caixa-preta, o estudo conecta a discretização em malha escalonada e a advecção Euleriana–Lagrangiana à estrutura espectral e à eficiência em tempo de execução (*wall-clock*) de solucionadores de Krylov *matrix-free*, estratégias de precondicionamento e decomposições por direções alternadas ao longo de simulações de maré $M_2$ em múltiplos ciclos.

---

## Sumário

- [1. Visão Geral](#1-visão-geral)
- [2. Referência Científica](#2-referência-científica)
- [3. Modelo Matemático](#3-modelo-matemático)
- [4. Metodologia Numérica (Etapas 0–5)](#4-metodologia-numérica-etapas-05)
- [5. Experimentos Computacionais Complementares (Etapas 6–7)](#5-experimentos-computacionais-complementares-etapas-67)
- [6. Resultados e Discussão (Síntese da Etapa 8)](#6-resultados-e-discussão-síntese-da-etapa-8)
- [7. Estrutura Bilíngue do Repositório](#7-estrutura-bilíngue-do-repositório)
- [8. Reprodutibilidade](#8-reprodutibilidade)
- [9. Referências](#9-referências)

---

## 1. Visão Geral

O problema central investigado neste trabalho é **como a discretização semi-implícita das equações bidimensionais de águas rasas produz sistemas lineares esparsos e como as propriedades espectrais e estruturais desses operadores discretos governam a convergência e o custo computacional de solucionadores iterativos e precondicionadores**.

A cadeia computacional integra seis camadas interdependentes documentadas nos notebooks:

1. **Modelagem Hidrodinâmica:** escoamento incompressível com superfície livre em uma bacia idealizada canal–plataforma forçada por uma maré semidiurna $M_2$ com atrito quadrático de fundo de Chézy e descontinuidade batimétrica.
2. **Discretização Numérica:** arranjo escalonado de elevação escalar e velocidades normais nas faces combinado com rastreamento Euleriano–Lagrangiano (ELM) sub-escalonado para os termos convectivos, contornando restrições explícitas de Courant–Friedrichs–Lewy (CFL) associadas às ondas de gravidade.
3. **Álgebra Linear Numérica:** eliminação algébrica das velocidades implícitas em um sistema pentadiagonal $A\boldsymbol{\eta}^{k+1} = \boldsymbol{b}^k$, implementado de forma puramente *matrix-free* com cinco arranjos de coeficientes em NumPy.
4. **Análise Espectral:** verificação de simetria e positividade definida estrita (SDP), decomposição espectral densa de referência (`eigvalsh`), estimadores *matrix-free* de extremos (Potências, Potência Inversa com CG interno e Lanczos com reortogonalização) e sensibilidade ao número de Courant $C_r$, batimetria e refinamento de malha.
5. **Solucionadores Iterativos:** comparação controlada entre Gradiente Conjugado sem precondicionamento (`CG`), escalamento diagonal de Jacobi (`PCG-Jacobi`), sobre-relaxação sucessiva simétrica (`PCG-SSOR`) e esquema de Direções Alternadas Implícitas (`ADI`) com algoritmo de Thomas vetorizado em lote.
6. **Desempenho Computacional:** separação entre compressão algébrica de iterações ($N_{\mathrm{iter}}$) e custo vetorizado por iteração ($T_{\mathrm{iter}}$) em NumPy, complementada por experimentos de portabilidade e escalabilidade em CPU com JAX/XLA (`float64`).

---

## 2. Referência Científica

> **Casulli, Vincenzo (1990).** *Semi-implicit finite difference methods for the two-dimensional shallow water equations.*  
> *Journal of Computational Physics*, **86**(1), 56–74.  
> DOI: [`https://doi.org/10.1016/0021-9991(90)90091-E`](<https://doi.org/10.1016/0021-9991(90)90091-E>)

---

## 3. Modelo Matemático

Sob a hipótese hidrostática ($H/L \ll 1$), as equações governantes de momento e continuidade em $(x, y, t)$ são:

$$
\begin{aligned}
& \frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} = -g\frac{\partial \eta}{\partial x} - \gamma u + \tau_x, \\\\[6pt]
& \frac{\partial v}{\partial t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} = -g\frac{\partial \eta}{\partial y} - \gamma v + \tau_y, \\\\[6pt]
& \frac{\partial \eta}{\partial t} + \frac{\partial (Hu)}{\partial x} + \frac{\partial (Hv)}{\partial y} = 0,
\end{aligned}
$$

onde $H = h + \eta$, $g = 9{,}81\ \mathrm{m/s^2}$, $\tau_x = \tau_y = 0$, e $\gamma = \frac{g\sqrt{u^2 + v^2}}{C_z^2 H}$ ($C_z = 80\ \mathrm{m^{1/2}/s}$). A bacia retangular $\Omega = [0, 6000] \times [0, 3000]\ \mathrm{m^2}$ possui canal central $\Omega_{\mathrm{canal}} = [0, 6000] \times [1350, 1650]\ \mathrm{m^2}$ com $h = 5{,}0\ \mathrm{m}$ e plataforma lateral com $h = 0{,}5\ \mathrm{m}$ (face de interface $h_v = 2{,}75\ \mathrm{m}$), forçada na boca oeste por $\eta_b(t) = 0{,}4\sin(2\pi t / 43200)$.

---

## 4. Metodologia Numérica (Etapas 0–5)

- **Malhas de referência:** Grossa $40 \times 20$ ($\Delta x = 150\ \mathrm{m}$, $N = 800$) e Fina $120 \times 60$ ($\Delta x = 50\ \mathrm{m}$, $N = 7\,200$).
- **Verificações discretas:** identidade discreta de Green com erro `0.0` e conservação global com fronteira aberta oeste com erro $\le 3{,}126\times 10^{-12}$.
- **Operador pentadiagonal $A\boldsymbol{\eta}^{k+1} = \boldsymbol{b}^k$:** simétrico ($\lVert A - A^\top \rVert_\infty = 0{,}0$), estritamente diagonalmente dominante (margem `1.0`) e esparsidade de `99,39%` (grossa) e `99,93%` (fina).
- **Auditoria da Seção 5.7:** separa explicitamente $\eta_b^n$ na profundidade da face oeste e avalia o atrito de Chézy nos pontos de partida do ELM, alterando $H_{\min}$ em menos de `0,8 mm`.

---

## 5. Experimentos Computacionais Complementares (Etapas 6–7)

- **JAX CPU (`0.10.2`, `float64`):** paridade numérica de $10^{-12}$–$10^{-11}$ em $120\ \mathrm{h}$, com *speedup* de `4.90x` ($40\times 20$) e `5.44x` ($120\times 60$) em 12 passos e expoente empírico de escalabilidade de `1.397` até $480 \times 240$ ($115\,200$ células). GPU não avaliada por restrição de armazenamento CUDA no ambiente WSL.

---

## 6. Resultados e Discussão (Síntese da Etapa 8)

| Método (`tol = 1e-10`) | Iter. Grossa ($N=800$) | Tempo Grossa (s) | Iter. Fina ($N=7200$) | Tempo Fina (s) |
| :--- | :---: | :---: | :---: | :---: |
| **CG** | $75$ | $0{,}002910$ | $229$ | $0{,}019725$ |
| **PCG-Jacobi** | $56$ | **$0{,}001831$** | $155$ | **$0{,}013955$** |
| **PCG-SSOR** | **$19$** | $0{,}032559$ | **$38$** | $0{,}521316$ |
| **ADI (Thomas em lote)** | $37$ | $0{,}028108$ | $111$ | $0{,}248062$ |

- **Simulações auditadas ($120\ \mathrm{h}$):** $H_{\min} = 0{,}072664\ \mathrm{m}$ (grossa $\Delta t = 60\ \mathrm{s}$), $0{,}073102\ \mathrm{m}$ (grossa $\Delta t = 360\ \mathrm{s}$) e $0{,}075859\ \mathrm{m}$ (fina $\Delta t = 60\ \mathrm{s}$), com erro relativo de massa $\le 7{,}455\times 10^{-7}$ e periodicidade $\max\lvert \eta(120)-\eta(108)\rvert \le 2{,}075\times 10^{-12}\ \mathrm{m}$.

---

## 7. Estrutura Bilíngue do Repositório

- **Site Quarto:** [`en/`](en/) e [`pt-BR/`](pt-BR/), com seletor de idioma global e entrada na raiz ([`index.html`](https://ederson-passos.github.io/applied-numerical-methods/)).
- **Notebooks:** [`implementation.en.ipynb`](docs/computational_work/scripts/implementation.en.ipynb) e [`implementation.pt-BR.ipynb`](docs/computational_work/scripts/implementation.pt-BR.ipynb) (sincronizados a partir de [`implementation.ipynb`](docs/computational_work/scripts/implementation.ipynb)).
- **Manuscritos (máx. 20 páginas):** [`docs/manuscript/en/main.pdf`](docs/manuscript/en/main.pdf) e [`docs/manuscript/pt-BR/main.pdf`](docs/manuscript/pt-BR/main.pdf).
- **Glossário técnico:** [`docs/i18n/glossary.md`](docs/i18n/glossary.md).
- **Apresentação do Seminário (somente em português):** [`docs/computational_work/apresentacao_casulli_1990.html`](docs/computational_work/apresentacao_casulli_1990.html).

---

## 8. Reprodutibilidade

Dependências fixadas em [`requirements.txt`](requirements.txt) (Python 3.11.9, `numpy==2.4.6`, `scipy==1.17.1`, `matplotlib==3.11.1`, `pillow==12.3.0`, além de `pandas` e `jax` nos notebooks). Evite executar *"Run All"* sem planejamento devido às simulações de $120\ \mathrm{h}$ e decomposições espectrais densas.

---

## 9. Referências

1. **Casulli, V. (1990).** Semi-implicit finite difference methods for the two-dimensional shallow water equations. *Journal of Computational Physics*, 86(1), 56–74.
2. **Atkinson, K., & Han, W. (2009).** *Theoretical Numerical Analysis: A Functional Analysis Framework*. Springer.
3. **Evans, L. C. (2010).** *Partial Differential Equations*. American Mathematical Society.
4. **Saad, Y. (2003).** *Iterative Methods for Sparse Linear Systems*. SIAM.
5. **Konzen, P. H. A. (2026).** *Matemática Numérica III: notas de aula* ([`docs/Template/references.bib`](docs/Template/references.bib)).
