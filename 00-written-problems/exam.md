<!-- GENERATED - do not edit. Run `python build.py` to regenerate. -->

# ONIA Written Problems

100 items: mc=100

---

## onia-q001 · Questão 42 · Eixo 6 · mc · 10 pts

Comparando as funções de ativação ReLU e sigmoid em camadas ocultas de redes neurais profundas, qual afirmação é CORRETA?

**Alternativas**

- **A)** A sigmoid é preferível porque produz saídas entre 0 e 1, evitando valores extremos
- **B)** A ReLU é preferível porque mitiga o vanishing gradient e é computacionalmente mais eficiente
- **C)** A sigmoid é preferível porque não tem o problema de "dying ReLU"
- **D)** A ReLU é preferível porque produz saídas normalizadas automaticamente
- **E)** A sigmoid é preferível porque sua curva suave permite melhor convergência em todas as camadas

**Resposta:** B

### Resolução

A alternativa B é a correta. A ReLU(x) = max(0, x) tem derivada 1 para x > 0 e 0 para x < 0. Em redes profundas, o gradiente que atravessa camadas com ReLU não é multiplicado por um fator menor que 1 na região positiva, o que mitiga o vanishing gradient. A sigmoid tem derivada máxima 0,25 (em x = 0) e se aproxima de 0 quando |x| cresce, pois satura em 0 ou 1: empilhar camadas sigmoides multiplica fatores pequenos e o gradiente desaparece. Além disso, a ReLU custa apenas uma comparação, enquanto a sigmoid exige exponencial e divisão, o que a torna computacionalmente mais eficiente.

A está incorreta: saídas entre 0 e 1 e saturação são exatamente a desvantagem da sigmoid. C está incorreta: a sigmoid evita o "dying ReLU", mas sofre de vanishing gradient. D está incorreta: a ReLU não produz saídas normalizadas; ela zera negativos. E está incorreta: a suavidade da sigmoid não garante melhor convergência em todas as camadas; em redes profundas ela converge mais devagar. Logo, B.

---

## onia-q002 · Questão 33 · Eixo 5 · mc · 10 pts

Um cientista de dados está treinando um classificador para identificar e-mails de spam. Ele testa três abordagens: (i) um modelo com alta variância e baixo viés, (ii) um modelo com baixa variância e alto viés, e (iii) um modelo com viés e variância balanceados. Qual das alternativas descreve CORRETAMENTE o trade-off viés-variância no contexto de aprendizado de máquina?

**Alternativas**

- **A)** Alto viés e alta variância sempre produzem os melhores resultados, pois cobrem mais casos possíveis.
- **B)** Modelos com alto viés tendem a subajustar (underfitting), enquanto modelos com alta variância tendem a sobreajustar (overfitting); o ideal é encontrar um equilíbrio que minimize o erro total.
- **C)** A variância pode ser eliminada completamente aumentando o tamanho do dataset, sem necessidade de regularização.
- **D)** O viés é causado apenas por dados de treinamento insuficientes e pode ser eliminado com mais épocas de treinamento.
- **E)** O trade-off viés-variância só se aplica a redes neurais profundas, não a modelos lineares.

**Resposta:** B

### Resolução

Em aprendizado supervisionado, o erro esperado se decompõe em viés² + variância + ruído. Modelos com alto viés fazem premissas fortes (ex.: regressão linear para relação não linear): erram no treino e no teste (underfitting). Modelos com alta variância são muito sensíveis aos dados de treino: ajustam o ruído e generalizam mal (overfitting). Como reduzir viés tende a aumentar variância e vice-versa, busca-se o ponto que minimiza o erro total, avaliado por validação cruzada.

A está incorreta: combinar alto viés e alta variância soma os dois problemas. C está incorreta: mais dados ajudam a reduzir variância, mas não a eliminam, e regularização é uma ferramenta complementar. D está incorreta: viés vem das premissas do modelo, e treinar mais épocas não remove viés estrutural. E está incorreta: o trade-off se aplica a qualquer modelo supervisionado, inclusive lineares. Portanto, B.

---

## onia-q003 · Questão 86 · Eixo 5 · mc · 10 pts

Em um ambiente de aprendizado por reforço (Reinforcement Learning), o agente equilibra exploração e exploitação usando a estratégia ε-greedy. Se ε = 0,1, qual é o comportamento esperado do agente?

**Alternativas**

- **A)** O agente sempre escolhe a ação com maior valor Q
- **B)** O agente escolhe uma ação aleatória em 10% das vezes e, nos 90% restantes, escolhe a ação com maior valor Q estimado
- **C)** O agente escolhe aleatoriamente 90% das vezes e a melhor ação conhecida em 10% das vezes
- **D)** O agente não realiza nenhuma exploração, apenas exploita
- **E)** O agente escolhe aleatoriamente 10% das vezes e, nos 90% restantes, escolhe a ação de menor valor Q para evitar armadilhas

**Resposta:** B

### Resolução

ε-greedy é uma política de decisão que balanceia exploração e explotação. Em cada passo: com probabilidade ε escolhe-se uma ação aleatória (exploração); com probabilidade 1 − ε escolhe-se argmax_a Q(a) (explotação). Para ε = 0,1, o agente explora em 10% das decisões e é guloso em 90% delas, exatamente a alternativa B.

A está incorreta: "sempre a ação de maior Q" é o comportamento com ε = 0. C está incorreta: 90% aleatório corresponderia a ε = 0,9, não 0,1. D está incorreta: com ε = 0 não há exploração alguma. E está incorreta: a parte gulosa escolhe o maior Q; escolher o menor Q não faz parte do ε-greedy. Logo, B.

---

## onia-q004 · Questão 21 · Eixo 5 · mc · 10 pts

Em um modelo de regressão logística treinado para prever a probabilidade de um cliente cancelar uma assinatura, o modelo retorna P(y=1|x) = 0.73. Qual é a interpretação CORRETA deste valor?

**Alternativas**

- **A)** O modelo classifica o cliente como "vai cancelar" porque 0.73 > 0.5.
- **B)** O modelo estima que há 73% de probabilidade de o cliente cancelar a assinatura, dado o conjunto de características x.
- **C)** O modelo está 73% seguro de sua previsão de que o cliente vai cancelar.
- **D)** Dos clientes com características semelhantes a x, 73% já cancelaram no passado.
- **E)** O modelo comete 27% de erro em suas previsões para este cliente.

**Resposta:** B

### Resolução

Para um cliente com características x, a regressão logística calcula z = w·x + b e devolve P(y=1|x) = 1/(1+e^(−z)). O valor 0,73 é, portanto, a probabilidade estimada de o evento y=1 (cancelar) ocorrer para esse x. A classificação binária é outra etapa: aplica-se um limiar t e decide-se y=1 se P ≥ t; com t = 0,5 o cliente seria classificado como "vai cancelar", mas o limiar é escolhido pelo problema, não fixado pelo valor.

A está incorreta: confunde probabilidade com decisão binária dependente de limiar. C está incorreta: 0,73 é probabilidade da classe, não confiança na previsão. D está incorreta: seria uma frequência histórica de clientes semelhantes, não a estimativa do modelo. E está incorreta: o complemento 0,27 não é taxa de erro. Logo, B.

---

## onia-q005 · Questão 37 · Eixo 6 · mc · 10 pts

Em uma CNN para reconhecimento de objetos em imagens, a primeira camada convolucional aprendeu filtros que detectam bordas horizontais, verticais e diagonais. As camadas mais profundas combinam essas bordas para formar texturas, e camadas ainda mais profundas detectam partes de objetos (olhos, narizes, rodas). Qual conceito de deep learning ilustra essa progressão de representações?

**Alternativas**

- **A)** Transfer learning — cada camada herda os pesos da camada anterior por meio de poda.
- **B)** Hierarquia de features — camadas rasas extraem características de baixo nível (bordas), enquanto camadas profundas combinam-nas para formar representações de alto nível (objetos complexos).
- **C)** Data augmentation — cada camada aplica transformações diferentes aos dados de entrada para aumentar a variedade de padrões.
- **D)** Regularização — camadas mais profundas possuem menos parâmetros para evitar overfitting.
- **E)** Dropout — camadas alternadas são desativadas para forçar a rede a aprender representações redundantes.

**Resposta:** B

### Resolução

Em CNNs, cada camada aplica filtros sobre a saída da anterior. As primeiras camadas veem pixels brutos e aprendem detectores simples (bordas, gradientes de cor). Camadas seguintes combinam essas respostas em padrões mais complexos (texturas, cantos), e as mais profundas compõem partes de objetos e objetos. Esse empilhamento de representações do simples ao abstrato é chamado de hierarquia de features, a alternativa B.

A está incorreta: transfer learning reutiliza pesos de um modelo treinado em outra tarefa; não há herança por poda. C está incorreta: data augmentation altera os dados de entrada, não é o mecanismo da progressão. D está incorreta: regularização limita o overfitting, não explica a hierarquia. E está incorreta: dropout é regularização estocástica, não desativação alternada de camadas. Logo, B.

---

## onia-q006 · Questão 34 · Eixo 5 · mc · 10 pts

Um dataset de classificação binária possui 1000 amostras: 950 da classe majoritária e 50 da classe minoritária. O pesquisador aplica SMOTE com k=5 vizinhos para equilibrar as classes.

**a)** Qual é o problema de usar apenas random oversampling (duplicação) neste caso? (3 pts)

**b)** Explique como o SMOTE gera novas amostras sintéticas. Qual é a fórmula utilizada? (4 pts)

**c)** Se o SMOTE gerar 450 novas amostras sintéticas da classe minoritária, qual será o novo balanceamento do dataset? (3 pts)

**Alternativas**

- **A)** (a) A duplicação preserva a distribuição original, mas causa underfitting; (b) x_novo = x_i + λ·(x_nn − x_i), com λ ~ U(0,1); (c) Ao final, 500 amostras na minoria, 1.450 no total e razão 19:1.
- **B)** (a) A duplicação causa overfitting, pois repete exatamente as mesmas amostras; (b) x_novo é a média aritmética dos k = 5 vizinhos mais próximos; (c) Ao final, 500 amostras na minoria, 1.450 no total e razão 1,9:1.
- **C)** (a) A duplicação causa overfitting, pois o modelo decora amostras idênticas; (b) x_novo = x_i + λ·(x_nn − x_i), com λ ~ U(0,1) e x_nn sorteado entre os k = 5 vizinhos; (c) Ao final, 500 amostras na minoria, 1.450 no total e razão 1,9:1.
- **D)** (a) A duplicação causa overfitting; (b) x_novo = x_i + λ·(x_nn − x_i), com λ ~ N(0,1); (c) Ao final, 450 amostras na minoria, 1.400 no total e razão 2,1:1.
- **E)** (a) A duplicação é neutra para o modelo, pois não muda a informação; (b) x_novo = x_i + λ, com λ constante; (c) Ao final, 500 amostras na minoria, 950 no total e razão 1:1.

**Resposta:** C

### Resolução

**a)** Random oversampling por duplicação copia amostras existentes. O classificador vê os mesmos pontos várias vezes e tende a memorizá-los, elevando a variância e o overfitting; não há informação nova.

**b)** O SMOTE, para cada amostra x_i da minoria, encontra seus k = 5 vizinhos mais próximos, sorteia um deles x_nn e gera x_novo = x_i + λ(x_nn − x_i), com λ ~ U(0,1). O novo ponto fica no segmento entre os dois, diversificando a minoria.

**c)** Minoria: 50 + 450 = 500; total: 950 + 500 = 1.450; razão 950/500 = 1,9:1 (antes 19:1).

Comparando: C traz (a) overfitting, (b) a fórmula correta com sorteio entre k vizinhos e (c) 500/1.450/1,9:1. A erra (a) e (c); B erra (b); D erra (b) e (c); E erra (a), (b) e (c). Logo, C.

---

## onia-q007 · Questão 100 · Eixo 5 · mc · 10 pts

Um sistema de recomendação retornou as seguintes 5 recomendações (ordenadas por relevância):

| Posição | Documento | Relevante? |
|---------|-----------|------------|
| 1 | Doc A | Sim |
| 2 | Doc B | Não |
| 3 | Doc C | Sim |
| 4 | Doc D | Sim |
| 5 | Doc E | Não |

O dataset contém um total de 10 documentos relevantes.

**a)** Compute Precision@3. (3 pts)

**b)** Compute Recall@3. (3 pts)

**c)** Compute Precision@5 e Recall@5. (4 pts)

**Fórmulas:**

$$\text{Precision@K} = \frac{\text{nº de relevantes nos top-K}}{K}$$

$$\text{Recall@K} = \frac{\text{nº de relevantes nos top-K}}{\text{total de relevantes}}$$

**Alternativas**

- **A)** P@3 = 3/3 = 1,0; R@3 = 2/10 = 0,2; P@5 = 3/5 = 0,6; R@5 = 3/10 = 0,3.
- **B)** P@3 = 2/3 ≈ 0,67; R@3 = 2/5 = 0,4; P@5 = 3/5 = 0,6; R@5 = 3/5 = 0,6.
- **C)** P@3 = 2/3 ≈ 0,67; R@3 = 2/10 = 0,2; P@5 = 2/5 = 0,4; R@5 = 2/10 = 0,2.
- **D)** P@3 = 2/3 ≈ 0,67; R@3 = 2/10 = 0,2; P@5 = 3/5 = 0,6; R@5 = 3/10 = 0,3.
- **E)** P@3 = 2/3 ≈ 0,67; R@3 = 2/10 = 0,2; P@5 = 4/5 = 0,8; R@5 = 4/10 = 0,4.

**Resposta:** D

### Resolução

**a) Precision@3:** relevantes no top-3 = 2 (Doc A e Doc C); P@3 = 2/3 ≈ 0,667 (66,7%).

**b) Recall@3:** R@3 = 2/10 = 0,2 (20%).

**c) Precision@5:** relevantes no top-5 = 3 (A, C, D); P@5 = 3/5 = 0,6 (60%). **Recall@5:** R@5 = 3/10 = 0,3 (30%).

Conferindo as alternativas: A usa 3 no top-3; B divide o recall por K; C ignora o Doc D; E conta 4 relevantes no top-5. A única com os quatro valores corretos é D.

---

## onia-q008 · Questão 02 · Eixo 5 · mc · 10 pts

Em um sistema de detecção de fraude bancária, o time de negócio afirma que é mais importante detectar o maior número possível de fraudes verdadeiras, mesmo que isso gere alguns falsos positivos (clientes inocentes sinalizados). Qual métrica o cientista de dados deve priorizar ao otimizar o modelo?

**Alternativas**

- **A)** Precisão (Precision), pois garante que as fraudes detectadas sejam realmente fraudes.
- **B)** Acurácia (Accuracy), pois mede o desempenho geral do modelo em todas as classes.
- **C)** Recall (Sensibilidade), pois maximiza a proporção de fraudes verdadeiras que são corretamente detectadas.
- **D)** F1-Score, pois equilibra perfeitamente precisão e recall em qualquer cenário.
- **E)** AUC-ROC, pois mede a capacidade geral de discriminação do modelo independente do limiar de classificação.

**Resposta:** C

### Resolução

Recall = VP/(VP + FN) é a fração de fraudes verdadeiras detectadas. Como o custo de um falso negativo (fraude não detectada) é alto e o time aceita falsos positivos, otimizar recall (fixando ou monitorando precisão) é o objetivo. Acurácia é dominada pela classe negativa em bases desbalanceadas; F1 e AUC-ROC são úteis, mas medem compromissos ou ordenação global, não a maximização de detecções no limiar usado.

A está incorreta: precisão minimiza falsos positivos, contrariando a prioridade. B está incorreta: acurácia é enganosa com fraude rara. D está incorreta: F1 equilibra as duas métricas, mas o cenário pede favorecer recall. E está incorreta: AUC-ROC mede discriminação global, não a detecção no limiar operacional. Logo, C.

---

## onia-q009 · Questão 10 · Eixo 6 · mc · 10 pts

Em um projeto de visão computacional para identificação de produtos em uma linha de montagem, o time de ML está arquitetando uma CNN. Eles precisam decidir entre usar camadas de Max Pooling ou Average Pooling após as camadas convolucionais. Qual afirmação descreve CORRETAMENTE a diferença prática entre essas duas abordagens de pooling?

**Alternativas**

- **A)** Max Pooling é mais adequado para detecção de características, pois retém o valor mais forte de cada região, enquanto Average Pooling suaviza a representação e pode perder informações de borda.
- **B)** Average Pooling é sempre melhor que Max Pooling porque preserva mais informações da imagem original.
- **C)** Max Pooling e Average Pooling produzem exatamente o mesmo resultado quando a janela de pooling é 2×2.
- **D)** Max Pooling é usado apenas em camadas de entrada, enquanto Average Pooling é usado em camadas intermediárias.
- **E)** Average Pooling é mais eficiente computacionalmente, mas Max Pooling é mais barato em termos de memória.

**Resposta:** A

### Resolução

Para uma janela 2×2, Max Pooling devolve max(v1..v4) e Average Pooling devolve (v1+v2+v3+v4)/4. Em visão, a ativação máxima indica a presença forte de um padrão (uma borda, uma textura) em qualquer posição da janela; por isso max pooling é o padrão para detecção e reduz a dimensionalidade mantendo os sinais mais discriminativos. A média mistura respostas fracas e fortes, suavizando a representação e podendo apagar detalhes.

B está incorreta: não há superioridade universal; average pode ser útil para regressão/segmentação. C está incorreta: os valores só coincidem se todos forem iguais. D está incorreta: ambos são usados em qualquer posição. E está incorreta: max pooling é tipicamente mais barato (comparações) que a média. Logo, A.

---

## onia-q010 · Questão 45 · Eixo 6 · mc · 10 pts

Em um modelo de linguagem baseado em Transformer, o mecanismo de autoatenção (self-attention) permite que cada token da sequência "preste atenção" a todos os outros tokens. Qual das alternativas descreve CORRETAMENTE o papel da Positional Encoding no Transformer?

**Alternativas**

- **A)** A Positional Encoding serve para normalizar as representações dos tokens, garantindo que todas tenham a mesma média e variância.
- **B)** A Positional Encoding adiciona informação sobre a posição de cada token na sequência, pois o mecanismo de self-attention, por si só, não possui noção de ordem dos elementos.
- **C)** A Positional Encoding é usada para mascarar tokens futuros durante o treinamento, impedindo que o modelo "roube" informações do futuro.
- **D)** A Positional Encoding converte tokens discretos em vetores contínuos densos, funcionando como uma camada de embedding.
- **E)** A Positional Encoding é responsável por calcular os pesos de atenção entre os tokens, determinando quais palavras são mais relevantes.

**Resposta:** B

### Resolução

Self-attention calcula pesos a partir de similaridades entre pares de tokens (QKᵀ/√d). Essa operação é equivariante a permutações: se a sequência é reordenada, as saídas são reordenadas do mesmo modo, sem que o modelo perceba a ordem original. Por isso o Transformer soma à embedding de cada token uma positional encoding (senoidal ou aprendida), que distingue a posição 1 da posição 2. Assim, "o gato comeu o rato" e "o rato comeu o gato" produzem entradas diferentes.

A está incorreta: normalizar representações é batch/layer norm. C está incorreta: mascarar o futuro é a máscara causal. D está incorreta: é o embedding. E está incorreta: é o cálculo de atenção. Logo, B.

---

## onia-q011 · Questão 23 · Eixo 6 · mc · 10 pts

Durante o treinamento de uma rede neural para classificação de imagens, é aplicada dropout com taxa p = 0.3. Qual é o efeito CORRETO do dropout no treinamento?

**Alternativas**

- **A)** Remove permanentemente 30% dos neurônios da rede, tornando o modelo menor e mais rápido.
- **B)** Durante cada iteração de treinamento, desativa aleatoriamente 30% dos neurônios, forçando a rede a não depender excessivamente de neurônios específicos.
- **C)** Reduz o learning rate em 30% para evitar divergência do treinamento.
- **D)** Zera 30% dos pesos da rede antes de cada forward pass, funcionando como regularização L2.
- **E)** Aumenta a capacidade da rede em 30%, permitindo que ela aprenda mais padrões.

**Resposta:** B

### Resolução

No treino com dropout, sorteia-se uma máscara binária m com P(m_j = 0) = p = 0,3; a saída da camada é y⊙m (e, na variante inverted dropout, escalada por 1/(1−p)). A cada batch a máscara muda, então nenhum neurônio é imprescindível: a rede aprende features redundantes e generaliza melhor. Na inferência a máscara é 1 para todos (com o ajuste de escala), usando a rede completa.

A está incorreta: os neurônios não são removidos permanentemente. C está incorreta: o learning rate não é alterado. D está incorreta: dropout zera ativações, não pesos, e não equivale a L2. E está incorreta: o efeito é reduzir overfitting, não aumentar a capacidade efetiva. Logo, B.

---

## onia-q012 · Questão 64 · Eixo 5 · mc · 10 pts

Em um sistema de recomendação de filmes, o pesquisador deseja representar as preferências dos usuários para gerar recomendações.

**a)** Compare as abordagens de filtragem colaborativa (collaborative filtering) e filtragem baseada em conteúdo (content-based filtering). Cite uma vantagem e uma desvantagem de cada. (4 pts)

**b)** Explique o problema de cold start em sistemas de recomendação. Apresente 3 estratégias para mitigá-lo. (4 pts)

**c)** Explique a diferença entre filtering colaborativa baseada em memória (memory-based) e baseada em modelo (model-based). Dê um exemplo de cada. (2 pts)

**Alternativas**

- **A)** (a) Colaborativa usa atributos dos itens e a baseada em conteúdo usa opiniões de outros usuários; (b) cold start é overfitting do modelo, resolvido com mais épocas de treino; (c) memory-based treina parâmetros (ex.: fatoração de matrizes) e model-based usa as interações diretamente (ex.: k-NN).
- **B)** (a) Colaborativa usa as preferências de outros usuários (não precisa de atributos dos itens, mas sofre cold start); a baseada em conteúdo usa atributos dos itens (funciona com poucos usuários, mas limita a diversidade). (b) Cold start é a falta de histórico de usuário/item; mitiga-se com popularidade, onboarding e metadados do perfil. (c) Memory-based usa as interações diretamente (ex.: k-NN); model-based treina parâmetros (ex.: fatoração de matrizes).
- **C)** (a) Colaborativa e baseada em conteúdo são idênticas, mudando só a fonte dos dados; (b) cold start é a falta de histórico, resolvido apenas removendo itens novos do catálogo; (c) memory-based e model-based diferem apenas no tamanho da matriz de usuários.
- **D)** (a) A baseada em conteúdo usa opiniões de outros usuários e a colaborativa usa atributos dos itens; (b) Cold start é a falta de histórico, mitigado com popularidade, onboarding e metadados; (c) memory-based usa as interações diretamente (ex.: k-NN) e model-based treina parâmetros (ex.: fatoração de matrizes).
- **E)** (a) A colaborativa não sofre cold start porque usa o histórico de todos os usuários; (b) cold start é resolvido apenas normalizando os dados; (c) ambos os tipos de filtragem exigem redes neurais.

**Resposta:** B

### Resolução

**a)** Filtragem colaborativa: usa as preferências de outros usuários ("quem gostou do que eu gostei"). Vantagem: não precisa de atributos dos itens. Desvantagem: cold start e esparsidade. Filtragem por conteúdo: usa atributos dos itens. Vantagem: recomenda para usuários com pouco histórico. Desvantagem: limita a diversidade (falta de serendipidade).

**b)** Cold start é a falta de dados sobre usuário ou item novo. Estratégias: recomendar popularidade, onboarding (questionário inicial) e usar metadados do perfil.

**c)** Memory-based usa as interações diretamente para calcular similaridade (ex.: k-NN). Model-based treina um modelo a partir das interações (ex.: fatoração de matrizes).

Comparando: A erra (a), (b) e (c); C erra (b) e (c); D erra (a); E erra todos os itens. Logo, B.

---

## onia-q013 · Questão 28 · Eixo 5 · mc · 10 pts

Em um sistema de recomendação de filmes, um novo usuário acabou de se cadastrar e ainda não avaliou nenhum filme. Ao mesmo tempo, um novo filme foi adicionado ao catálogo sem nenhuma avaliação de usuários. Qual conceito de aprendizado de máquina descreve esse problema e quais das seguintes abordagens são VIÁVEIS para mitigá-lo?

**Alternativas**

- **A)** O problema é overfitting; a solução é aumentar o tamanho do dataset com mais filmes.
- **B)** O problema é cold start; uma possível abordagem é usar metadados do perfil do usuário (gênero, idade) e atributos do filme (gênero, diretor) para fazer recomendações iniciais baseadas em conteúdo.
- **C)** O problema é underfitting; a solução é tornar o modelo de recomendação mais complexo, adicionando mais camadas.
- **D)** O problema é data leakage; a solução é remover o filme novo do dataset antes do treinamento.
- **E)** O problema é vanishing gradient; a solução é usar uma rede neural mais rasa.

**Resposta:** B

### Resolução

Cold start é o problema de recomendar sem histórico. Há três variantes: usuário novo (sem avaliações), item novo (sem usuários que o avaliaram) e sistema novo (sem interações). Enquanto não há dados colaborativos, pode-se: usar conteúdo (atributos do item + perfil declarado), recomendar popularidade, pedir preferências no cadastro e usar modelos híbridos. Depois, as interações coletadas alimentam o modelo colaborativo.

A está incorreta: overfitting é problema de generalização; mais filmes não geram histórico do usuário. C está incorreta: underfitting não descreve o problema. D está incorreta: não há vazamento de dados; remover o filme novo não ajuda. E está incorreta: não há relação com vanishing gradient. Logo, B.

---

## onia-q014 · Questão 73 · Eixo 6 · mc · 10 pts

Um engenheiro de ML está construindo um modelo de classificação de imagens para detectar doenças em plantações. O dataset é muito pequeno (200 imagens) e as classes estão desbalanceadas.

**a)** Explique o problema de overfitting em contextos com datasets pequenos. Por que redes neurais profundas são especialmente vulneráveis a esse problema? (3 pts)

**b)** Nomeie e explique 3 técnicas de regularização que podem ser usadas para reduzir overfitting: uma aplicada aos dados, uma aplicada à arquitetura da rede, e uma aplicada ao processo de treinamento. (6 pts)

**c)** Explique o conceito de early stopping e como ele se relaciona com o trade-off entre underfitting e overfitting. (1 pt)

**Alternativas**

- **A)** (a) Com poucos dados a rede decora ruído; redes profundas têm milhões de parâmetros para poucos exemplos, então o overfitting é grave. (b) Dados: data augmentation; arquitetura: dropout; treinamento: early stopping. (c) Early stopping para quando a validação deixa de melhorar: treino curto subajusta, treino longo sobreajusta.
- **B)** (a) Com poucos dados a rede decora ruído; redes profundas têm milhões de parâmetros para poucos exemplos. (b) Dados: data augmentation; arquitetura: dropout; treinamento: aumentar o número de épocas. (c) Early stopping para quando a validação deixa de melhorar.
- **C)** (a) Com poucos dados há underfitting, pois a rede não vê exemplos suficientes. (b) Dados: remover exemplos ruidosos; arquitetura: aumentar a profundidade; treinamento: treinar mais épocas. (c) Early stopping sempre aumenta o overfitting, pois para o treino antes da convergência.
- **D)** (a) Com poucos dados a rede decora ruído. (b) Dados: normalizar as imagens; arquitetura: reduzir o número de camadas; treinamento: aumentar a taxa de aprendizado. (c) Early stopping não tem relação com underfitting nem com overfitting.
- **E)** (a) Com poucos dados a rede decora ruído. (b) Dados: data augmentation; arquitetura: congelar todas as camadas; treinamento: usar validação cruzada. (c) Early stopping é equivalente a treinar por mais épocas.

**Resposta:** A

### Resolução

**a)** Overfitting ocorre quando o modelo decora o treino em vez de aprender padrões. Com 200 imagens e redes profundas de milhões de parâmetros, há capacidade demais para poucos exemplos: a acurácia de treino sobe e a de validação cai.

**b)** 1. Dados: data augmentation (rotações, flips, recortes) aumenta a variedade vista a cada época. 2. Arquitetura: dropout desliga neurônios aleatoriamente, evitando coadaptação. 3. Treinamento: early stopping interrompe quando a validação piora.

**c)** Early stopping monitora a validação: treino curto → underfitting; treino longo → overfitting; ele escolhe o ponto de melhor generalização.

Comparando: B lista mais épocas como regularização (errado); C diz underfitting em (a) e inverte (c); D sugere aumentar o learning rate; E diz que early stopping equivale a mais épocas. Logo, A.

---

## onia-q015 · Questão 07 · Eixo 6 · mc · 10 pts

Em uma rede neural profunda para classificação de imagens médicas, o time de ML está debatendo qual função de ativação usar nas camadas ocultas. O treinamento apresenta vanishing gradient, e o modelo está convergindo muito lentamente. Qual das funções de ativação abaixo é MAIS adequada para mitigar esse problema?

**Alternativas**

- **A)** Sigmoid, pois sua derivada é sempre positiva e evita gradientes negativos.
- **B)** Tanh, pois produz saídas centradas em zero e tem derivada maior que a sigmoid.
- **C)** ReLU, pois seu gradiente é constante e igual a 1 para valores positivos, evitando o desvanecimento.
- **D)** Softmax, pois normaliza as saídas da rede para que os gradientes sejam sempre estáveis.
- **E)** Linear, pois não altera o sinal do gradiente em nenhuma camada.

**Resposta:** C

### Resolução

O vanishing gradient surge porque o gradiente retropropagado é o produto de derivadas camada a camada. Para a sigmoid, σ' = σ(1−σ) ≤ 0,25; para tanh, tanh' = 1 − tanh² ≤ 1, mas satura nos extremos. Multiplicar muitos fatores menores que 1 faz o gradiente desaparecer. A ReLU(x) = max(0,x) tem derivada 1 para x > 0, preservando o sinal nas camadas ocultas (e é barata de calcular). Para x < 0 a derivada é 0, causando "dying ReLU", um problema menos grave que o vanishing gradient.

A está incorreta: a derivada máxima da sigmoid é 0,25. B está incorreta: tanh ainda satura. D está incorreta: softmax é para a saída. E está incorreta: ativação linear remove a não linearidade. Logo, C.

---

## onia-q016 · Questão 66 · Eixo 6 · mc · 10 pts

O dropout é uma técnica de regularização amplamente utilizada em redes neurais. Durante o treinamento, uma taxa p = 0.5 é aplicada.

**a)** Explique como o dropout funciona durante o treinamento e como ele é diferente durante a inferência (predição). (3 pts)

**b)** Por que o dropout pode ser interpretado como um método de ensemble? Explique a conexão entre dropout e a combinação de múltiplos modelos. (4 pts)

**c)** Em quais tipos de camadas o dropout é tipicamente aplicado e em quais ele NÃO deve ser usado? Justifique. (3 pts)

**Alternativas**

- **A)** (a) No treino todos os neurônios ficam ativos; na inferência 50% são zerados. (b) Cada máscara gera uma sub-rede e a inferência aproxima a média delas, como um ensemble. (c) Aplica-se em camadas densas; não na saída, em pooling ou em convoluções padrão.
- **B)** (a) No treino, cada neurônio é zerado com probabilidade p a cada batch; na inferência todos ficam ativos com escala. (b) Dropout é ensemble porque treina vários modelos independentes e escolhe o melhor na validação. (c) Deve ser aplicado na saída para calibrar as probabilidades.
- **C)** (a) No treino, cada neurônio é zerado com probabilidade p a cada batch; na inferência todos ficam ativos com escala. (b) Cada máscara gera uma sub-rede; a inferência aproxima a média delas. (c) Deve ser aplicado em todas as camadas, inclusive convoluções e pooling, pois sempre reduz overfitting.
- **D)** (a) No treino, cada neurônio é zerado com probabilidade p a cada batch; na inferência todos ficam ativos com escala (1 − p). (b) Cada máscara gera uma sub-rede; treinar com dropout treina 2^N sub-redes com pesos compartilhados, e a inferência aproxima a média delas, como um ensemble. (c) Aplica-se em camadas densas; não se usa na saída, em pooling ou em convoluções padrão (neurônios vizinhos correlacionados).
- **E)** (a) No treino o dropout zera 50% dos pesos; na inferência os pesos são restaurados. (b) Dropout não é ensemble, é apenas ruído de regularização. (c) Só pode ser aplicado na camada de entrada.

**Resposta:** D

### Resolução

**a)** No treino, cada neurônio é zerado com probabilidade p = 0,5, máscara diferente a cada batch. Na inferência, todos ficam ativos; com inverted dropout, as ativações do treino já foram escaladas por 1/(1−p) e nada mais é feito.

**b)** Cada máscara define uma sub-rede; há 2^N possíveis. Treinar com dropout otimiza todas elas com pesos compartilhados, e a inferência aproxima a média das previsões, como um ensemble.

**c)** Aplica-se em camadas densas. Não se usa na saída (instabilidade nas previsões), em pooling (sem parâmetros) nem em convoluções padrão (neurônios vizinhos são correlacionados; existe a variante spatial dropout, que desliga canais).

Comparando: A inverte treino e inferência; B chama ensemble de seleção de modelo e sugere usar na saída; C manda aplicar em tudo; E zera pesos e restringe à entrada. Logo, D.

---

## onia-q017 · Questão 48 · Eixo 6 · mc · 10 pts

Um pesquisador deseja classificar imagens de raio-X torácico usando uma rede neural treinada no ImageNet. Ele decide congelar as camadas convolucionais da rede pré-treinada e treinar apenas as camadas densas finais para a nova tarefa.

**a)** Qual é a principal vantagem de usar transfer learning neste cenário? (3 pts)

**b)** Em que camadas da rede pré-treinada estão armazenadas as representações mais genéricas (bordas, texturas) e em que camadas estão as representações mais específicas (objetos complexos)? (4 pts)

**c)** Se o pesquisador decidisse fazer fine-tuning completo (descongelando todas as camadas), qual seria o risco principal, considerando que o dataset de raio-X é pequeno? (3 pts)

**Justifique cada resposta.**

**Alternativas**

- **A)** (a) A vantagem é treinar do zero mais rápido. (b) Representações específicas estão nas camadas iniciais e genéricas nas finais. (c) O risco principal é underfitting, pois as camadas congeladas são simples demais.
- **B)** (a) Aproveitar representações do ImageNet e treinar com poucos dados. (b) Genéricas nas camadas iniciais/intermediárias; específicas nas finais. (c) O risco é o treinamento ficar lento demais, sem efeito na generalização.
- **C)** (a) Aproveitar representações do ImageNet e treinar com poucos dados, com menor custo. (b) Genéricas nas camadas iniciais/intermediárias; específicas nas finais. (c) Overfitting e degradação dos pesos pré-treinados ao atualizá-los com poucos dados.
- **D)** (a) A vantagem é reutilizar os rótulos do ImageNet. (b) Genéricas nas camadas finais, pois foram treinadas nas 1000 classes; específicas nas iniciais. (c) Overfitting e degradação dos pesos pré-treinados.
- **E)** (a) A vantagem é evitar qualquer ajuste de pesos. (b) Genéricas nas camadas iniciais; específicas nas finais. (c) O risco é não haver gradiente suficiente.

**Resposta:** C

### Resolução

**a)** Aproveitar representações visuais do ImageNet (bordas, texturas, formas) e treinar apenas as camadas finais: bom desempenho com poucos dados, menor custo e menos overfitting.

**b)** Representações genéricas (bordas, texturas, cores) ficam nas camadas iniciais/intermediárias, úteis para qualquer tarefa de visão. As específicas (partes de objetos, classes) ficam nas finais, refinadas para as 1000 classes do ImageNet.

**c)** Fine-tuning completo com dataset pequeno arrisca overfitting (milhões de parâmetros para poucas amostras) e degradar os pesos genéricos já úteis com passos de gradiente ruidosos.

Comparando: A inverte (b) e fala em underfitting; B erra (c); D inverte (b); E diz que não há ajuste. Logo, C.

---

## onia-q018 · Questão 60 · Eixo 5 · mc · 10 pts

Um modelo de regressão apresenta os seguintes resultados:

| Métrica | Treino | Teste |
|---------|--------|-------|
| R² | 0.98 | 0.45 |
| Erro MSE | 12.3 | 89.7 |

**a)** O que a discrepância entre os valores de R² de treino e teste indica sobre o modelo? (3 pts)

**b)** Nomeie e explique duas estratégias que poderiam ser aplicadas para reduzir esse problema. (4 pts)

**c)** Se o R² de treino fosse 0.52 e o R² de teste fosse 0.48, o que isso indicaria? (3 pts)

**Alternativas**

- **A)** (a) Underfitting: o modelo é simples demais. (b) Aumentar a complexidade do modelo e treinar mais épocas. (c) Overfitting claro, pois o treino é maior que o teste.
- **B)** (a) Overfitting: R² alto no treino e baixo no teste, com MSE muito maior no teste. (b) Regularização L1/L2 e early stopping (ou reduzir a complexidade / coletar mais dados). (c) Generalização boa (gap de 0,04), mas R² absoluto moderado sugere underfitting ou problema difícil.
- **C)** (a) Overfitting. (b) Remover a validação cruzada e usar todo o dataset no treino. (c) Overfitting, pois 0,52 > 0,48.
- **D)** (a) Dataset desbalanceado. (b) Normalizar os dados e aumentar o learning rate. (c) Generalização boa.
- **E)** (a) Overfitting. (b) Regularização L1/L2 e early stopping. (c) O modelo é perfeito, pois teste ≈ treino.

**Resposta:** B

### Resolução

**a)** R² treino 0,98 × teste 0,45 e MSE 12,3 × 89,7: o modelo ajusta o treino e falha em dados novos → overfitting.

**b)** Regularização L1/L2 (penaliza pesos grandes; L1 zera irrelevantes, L2 encolhe) e early stopping (para quando a validação piora). Outras: reduzir complexidade, mais dados, validação cruzada.

**c)** R² treino 0,52 e teste 0,48: gap 0,04 → boa generalização; mas R² ≈ 0,5 é moderado, indicando underfitting ou problema difícil.

Comparando: A diz underfitting em (a) e sugere mais complexidade; C sugere remover validação; D culpa desbalanceamento; E chama R² ≈ 0,5 de perfeito. Logo, B.

---

## onia-q019 · Questão 55 · Eixo 6 · mc · 10 pts

Um pesquisador está treinando uma rede neural e percebe que o loss oscila muito entre épocas, sem convergir. Ele usa taxa de aprendizado fixa de 0.1.

**a)** Explique o que acontece quando a taxa de aprendizado é muito alta durante o treinamento. Qual é o efeito no caminho percorrido pelo otimizador no espaço de parâmetros? (3 pts)

**b)** Explique o conceito de learning rate scheduling. Descreva duas estratégias comuns de agendamento e quando cada uma é indicada. (4 pts)

**c)** O pesquisador considera usar ReduceLROnPlateau. Explique como essa estratégia funciona e qual é a intuição por trás dela. (3 pts)

**Alternativas**

- **A)** (a) LR alto acelera e estabiliza a convergência. (b) Step decay e cosine annealing são estratégias de scheduling. (c) ReduceLROnPlateau aumenta o LR quando a métrica piora.
- **B)** (a) LR alto faz o otimizador oscilar e pode divergir. (b) Learning rate scheduling é manter o LR fixo para estabilidade. (c) ReduceLROnPlateau monitora a validação e reduz o LR após paciência, permitindo ajuste fino.
- **C)** (a) LR alto causa vanishing gradient. (b) Step decay e cosine annealing. (c) ReduceLROnPlateau reduz o LR quando o treino melhora, para acelerar.
- **D)** (a) LR alto faz o otimizador oscilar e pode divergir. (b) Warmup e aumentar o LR ao longo do tempo são as estratégias indicadas. (c) ReduceLROnPlateau monitora a validação e reduz o LR após paciência.
- **E)** (a) Passos grandes ultrapassam o mínimo: o caminho oscila/zigzagueia e pode divergir. (b) Scheduling ajusta o LR ao longo do treino; step decay corta por degraus (quando se sabe quando estabiliza) e cosine annealing decai suavemente (ajuste fino final). (c) ReduceLROnPlateau monitora a métrica de validação e reduz o LR após paciência, permitindo passos menores perto do mínimo.

**Resposta:** E

### Resolução

**a)** LR alto → passos grandes: o otimizador ultrapassa o mínimo, ziguezagueia e pode divergir.

**b)** Scheduling ajusta o LR ao longo do treino. Step decay: reduz por fator em épocas fixas, útil quando se sabe quando o modelo estabiliza. Cosine annealing: decaimento suave seguindo cosseno, útil para transição fina no final.

**c)** ReduceLROnPlateau monitora a métrica de validação e reduz o LR após N épocas sem melhora (paciência). Intuição: perto do mínimo os passos grandes impedem ajuste fino; reduzir o LR permite refinar.

Comparando: A e C erram a mecânica do LR alto/plateau; B diz que scheduling é manter fixo; D sugere aumentar o LR. Logo, E.

---

## onia-q020 · Questão 17 · Eixo 6 · mc · 10 pts

Um time de ML está projetando uma CNN para classificar raio-X de tórax. Eles estão debatendo entre usar apenas camadas convolucionais com stride=2 para reduzir a dimensionalidade ou usar camadas de Max Pooling após as convoluções. Qual afirmação descreve CORRETAMENTE a vantagem de usar Max Pooling em vez de stride=2 na convolução?

**Alternativas**

- **A)** Max Pooling é mais eficiente porque não tem parâmetros treináveis, ao contrário da convolução com stride=2, que não reduz a dimensionalidade.
- **B)** Max Pooling adiciona parâmetros aprendíveis que melhoram a capacidade de representação da rede.
- **C)** Max Pooling reduz a dimensionalidade mantendo invariância a pequenas translações, algo que stride=2 na convolução não garante.
- **D)** Max Pooling aumenta a resolução da imagem, permitindo que as camadas seguintes vejam mais detalhes.
- **E)** Max Pooling é necessário para que a rede possa lidar com imagens de tamanhos diferentes.

**Resposta:** C

### Resolução

A alternativa C está correta porque o Max Pooling reduz a dimensionalidade espacial mantendo certa invariância a pequenas translações: deslocamentos do padrão dentro da janela preservam o valor máximo, enquanto na convolução com stride=2 a resposta depende da posição. A alternativa A está incorreta: a convolução com stride=2 reduz a dimensionalidade (não o contrário) e a ausência de parâmetros não é a vantagem central. B está incorreta: Max Pooling não tem parâmetros aprendíveis. D está incorreta: pooling reduz a resolução. E está incorreta: pooling não é essencial para tamanhos diferentes. Logo, C.

---

## onia-q021 · Questão 26 · Eixo 6 · mc · 10 pts

Durante o treinamento de uma rede neural profunda com muitas camadas, os gradientes calculados no backpropagation tornam-se extremamente pequenos nas primeiras camadas, impedindo o aprendizado efetivo.

**a)** Qual é o nome deste problema? Explique sua causa matemática (relação com a regra da cadeia no backpropagation). (3 pts)

**b)** A arquitetura **LSTM** foi projetada para mitigar este problema em RNNs. Explique como as gates (forget gate, input gate, output gate) ajudam a preservar o fluxo de gradientes ao longo do tempo. (4 pts)

**c)** A arquitetura **ResNet** mitiga o mesmo problema em redes feedforward. Explique o conceito de skip connections (conexões residuais) e por que elas facilitam o fluxo de gradientes. (3 pts)

**Assinale a alternativa que sintetiza corretamente as respostas aos itens a), b) e c).**

**Alternativas**

- **A)** É o exploding gradient, causado pela multiplicação de Jacobianos maiores que 1; as gates da LSTM amplificam o gradiente e as skip connections eliminam a retropropagação.
- **B)** É o vanishing gradient, causado pela multiplicação repetida de Jacobianos de norma menor que 1; as gates da LSTM preservam o cell state por caminhos aditivos e as skip connections criam um caminho identidade que leva o gradiente diretamente às camadas anteriores.
- **C)** É o overfitting, causado pelo excesso de parâmetros; as gates da LSTM servem para reduzir parâmetros e as skip connections normalizam as ativações.
- **D)** É o vanishing gradient, causado pela derivada da função de perda; a LSTM o resolve substituindo a regra da cadeia por atenção e a ResNet, aplicando batch normalization em cada bloco.
- **E)** É o desvanecimento da acurácia, causado por poucos dados; LSTM e ResNet resolvem porque congelam as primeiras camadas.

**Resposta:** B

### Resolução

**a) Vanishing gradient.** É o desaparecimento do gradiente ao longo das camadas: cada camada multiplica o gradiente pelo Jacobiano local da sua transformação. Como o gradiente atravessa o produto de muitos Jacobianos, se as normas forem menores que 1 o produto decai exponencialmente (por exemplo, 0,9^50 ≈ 0,005), e as primeiras camadas recebem sinais quase nulos e praticamente não aprendem.

**b) LSTM.** As gates (forget, input, output) modulam o cell state: c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t. O caminho de c_t é aditivo: o gradiente flui por somas em vez de multiplicações repetidas, e a forget gate controla quanto do estado antigo é preservado. Assim, o gradiente não é forçado a atravessar todos os Jacobianos multiplicados a cada passo de tempo.

**c) ResNet.** A skip connection calcula y = F(x) + x. O gradiente é ∂L/∂x = ∂L/∂y · (1 + ∂F/∂x): o termo 1 é um caminho identidade que transporta o gradiente sem atenuação, mesmo que ∂F/∂x seja pequeno.

**Resposta: B.**

---

## onia-q022 · Questão 15 · Eixo 5 · mc · 10 pts

Em um projeto de classificação de imagens para diagnóstico médico, o time de ML treinou dois modelos: Modelo A (mais simples, com poucas camadas) e Modelo B (mais profundo, com muitas camadas). O Modelo A obteve 75% de acurácia no treinamento e 73% no teste. O Modelo B obteve 99% no treinamento e 71% no teste. Qual conceito de ML explica melhor o comportamento do Modelo B?

**Alternativas**

- **A)** Underfitting, pois o modelo é simples demais para capturar os padrões dos dados.
- **B)** Overfitting, pois o modelo memorizou os dados de treinamento e não generaliza bem para dados novos.
- **C)** Data leakage, pois o Modelo B teve acesso aos dados de teste durante o treinamento.
- **D)** Bias alto, pois o modelo complexo tem dificuldade em ajustar os dados de treinamento.
- **E)** Collapse de gradiente, pois o Modelo B tem camadas demais e os gradientes se tornam instáveis.

**Resposta:** B

### Resolução

A alternativa B está correta porque o Modelo B apresenta alta acurácia no treinamento (99%) mas baixa no teste (71%), o que é a característica clássica do overfitting: o modelo memorizou os dados de treinamento (incluindo ruído) e não consegue generalizar para dados novos. A alternativa A está incorreta porque underfitting resultaria em baixa acurácia tanto no treinamento quanto no teste. A alternativa C poderia explicar alta acurácia no teste, não baixa. A alternativa D está incorreta porque bias alto resultaria em baixa acurácia no treinamento. A alternativa E descreveria instabilidade no treinamento, não necessariamente a discrepância treino-teste.

**Resposta: B.**

---

## onia-q023 · Questão 65 · Eixo 3 · mc · 10 pts

Um pesquisador tem um dataset de 500 imagens de gatos para classificação binária. As imagens são todas 224×224 pixels com 3 canais de cor (RGB).

**a)** Nomeie e explique 4 técnicas comuns de data augmentation para imagens. (4 pts)

**b)** Se o pesquisador aplicar random horizontal flip com probabilidade 0.5 e random rotation de ±15°, como essas transformações ajudam a reduzir overfitting? (3 pts)

**c)** Por que data augmentation NÃO deve ser aplicado no conjunto de teste? (3 pts)

**Assinale a alternativa que sintetiza corretamente as respostas aos itens a), b) e c).**

**Alternativas**

- **A)** Quatro técnicas comuns são flip horizontal, rotação, crop aleatório e ajuste de brilho/contraste. Flip e rotação geram variações plausíveis das imagens de treino, forçando o modelo a aprender características invariantes e reduzindo o overfitting. No teste, augmentation não deve ser aplicado porque distorceria os dados avaliados e as métricas não refletiriam o desempenho real.
- **B)** Quatro técnicas comuns são flip horizontal, rotação, crop aleatório e ajuste de brilho/contraste. Flip e rotação aumentam o número de parâmetros do modelo, o que reduz o overfitting. No teste, augmentation é recomendado para deixar os dados mais variados e a métrica mais robusta.
- **C)** Quatro técnicas comuns são dropout, batch normalization, early stopping e regularização L2. Flip e rotação reduzem a variância das ativações e por isso diminuem o overfitting. No teste, augmentation deve ser aplicado para simular condições reais.
- **D)** Quatro técnicas comuns são flip horizontal, rotação, crop aleatório e ajuste de brilho/contraste. Flip e rotação substituem a necessidade de um conjunto de validação, pois já criam dados novos. No teste, augmentation não deve ser aplicado porque as imagens de teste são sempre idênticas às de treino.
- **E)** Quatro técnicas comuns são flip horizontal, rotação, crop aleatório e ajuste de brilho/contraste. Flip e rotação tornam o dataset de treino maior em disco, permitindo mais épocas. No teste, augmentation não deve ser aplicado porque o modelo já memorizou as transformações.

**Resposta:** A

### Resolução

**a)** 4 técnicas de data augmentation para imagens:

1. **Horizontal Flip (Espelhamento horizontal):** inverte a imagem no eixo horizontal. Um gato olhando para a esquerda passa a olhar para a direita. Útil porque a classe do objeto não muda com o espelhamento.

2. **Rotação (Rotation):** rotaciona a imagem por um ângulo aleatório (por exemplo, ±15°). Ajuda o modelo a reconhecer o objeto em diferentes orientações.

3. **Crop (Recorte aleatório):** recorta uma porção aleatória da imagem e redimensiona para o tamanho original. O modelo aprende a reconhecer o objeto mesmo quando ele não está centralizado ou está parcialmente oculto.

4. **Ajuste de brilho/contraste:** altera aleatoriamente o brilho ou o contraste. O modelo aprende a reconhecer o objeto em diferentes condições de iluminação.

**b)** O **random horizontal flip** (p = 0,5) espelha metade das imagens de treino, duplicando virtualmente o dataset: o modelo vê a mesma imagem em duas orientações e aprende que a classe não depende da direção. O **random rotation** (±15°) apresenta variações que não existiam no dataset original. Ambas reduzem o overfitting porque aumentam a diversidade do treino sem coletar imagens novas e forçam o modelo a aprender características invariantes (formato, textura) em vez de posições exatas.

**c)** O augmentation serve para diversificar os dados de **treino**. No **teste** queremos avaliar o desempenho real em dados não modificados: aplicar augmentation avaliaria o modelo em dados artificiais, a métrica não refletiria a produção e as previsões variariam sem necessidade.

**Resposta: A.**

---

## onia-q024 · Questão 30 · Eixo 5 · mc · 10 pts

Um modelo de regressão linear foi avaliado e obteve R² = 0.85. Qual interpretação é CORRETA?

**Alternativas**

- **A)** 85% das predições do modelo estão corretas.
- **B)** O modelo explica 85% da variância total da variável dependente.
- **C)** O modelo comete 15% de erro em suas predições.
- **D)** 85% dos dados de treinamento foram usados para ajustar o modelo.
- **E)** O modelo tem 85% de probabilidade de acertar a próxima previsão.

**Resposta:** B

### Resolução

A alternativa B está correta porque o R² (coeficiente de determinação) mede a proporção da variância total da variável dependente que é explicada pelo modelo de regressão. Um R² = 0,85 significa que 85% da variância dos dados é capturada pelo modelo. A alternativa A está incorreta porque R² não mede taxa de acerto: não é uma classificação. A alternativa C está incorreta porque 1 − R² não é a taxa de erro do modelo. A alternativa D está incorreta porque R² não tem relação com a fração de dados usados. A alternativa E está incorreta porque R² não é uma probabilidade de acerto.

**Resposta: B.**

---

## onia-q025 · Questão 04 · Eixo 5 · mc · 10 pts

Considere um problema de classificação em que um cientista de dados está decidindo entre usar um Perceptron simples ou uma Support Vector Machine (SVM) com kernel RBF. Os dados têm 500 amostras e 20 features, e a fronteira de decisão não é linearmente separável. Qual das afirmações explica melhor por que a SVM com kernel RBF seria mais adequada que o Perceptron neste caso?

**Alternativas**

- **A)** O Perceptron não consegue lidar com dados de alta dimensão, enquanto a SVM funciona com qualquer número de features.
- **B)** O kernel RBF permite que a SVM mapeie os dados para um espaço de maior dimensionalidade onde a separação linear pode ser possível, algo que o Perceptron linear não consegue fazer.
- **C)** O Perceptron é um algoritmo não-supervisionado e não pode ser usado para classificação, ao contrário da SVM.
- **D)** A SVM com kernel RBF sempre tem menos overfitting que um Perceptron, independentemente dos dados.
- **E)** O Perceptron só funciona com dados binários (0 e 1), enquanto a SVM aceita dados contínuos.

**Resposta:** B

### Resolução

A alternativa B está correta porque o kernel RBF (Radial Basis Function) mapeia os dados para um espaço de dimensão infinita onde a separação linear pode ser possível, mesmo quando os dados originais não são linearmente separáveis. O Perceptron é um classificador linear que não consegue aprender fronteiras de decisão não lineares. A alternativa A está incorreta porque o Perceptron funciona com qualquer número de features. A alternativa C está incorreta porque o Perceptron é supervisionado. A alternativa D está incorreta porque a SVM também pode overfitar. A alternativa E está incorreta porque o Perceptron aceita dados contínuos.

**Resposta: B.**

---

## onia-q026 · Questão 05 · Eixo 5 · mc · 10 pts

Em um dataset de clientes de um e-commerce, um cientista de dados quer segmentar os clientes em grupos com comportamentos de compra similares. Ele não possui rótulos prévios para os grupos. Considere que ele está escolhendo entre K-Means, DBSCAN e clustering hierárquico aglomerativo. Qual afirmação descreve CORRETAMENTE uma limitação do K-Means para este problema específico?

**Alternativas**

- **A)** O K-Means não funciona com dados contínuos, apenas com dados categóricos.
- **B)** O K-Means assume que os clusters têm formatos esféricos e tamanhos aproximadamente iguais, o que pode ser problemático se os grupos de clientes tiverem formas irregulares ou tamanhos muito diferentes.
- **C)** O K-Means requer que o número de clusters seja definido a priori e não pode ser ajustado depois do treinamento.
- **D)** O K-Means é mais lento que DBSCAN para qualquer tamanho de dataset.
- **E)** O K-Means não consegue lidar com dados que possuem valores faltantes.

**Resposta:** B

### Resolução

A alternativa B está correta porque o K-Means assume clusters com formato esférico e tamanhos aproximadamente iguais (pois usa distância euclidiana ao centróide), o que pode ser problemático quando os grupos de clientes têm formas irregulares ou tamanhos muito diferentes. Nesse caso, DBSCAN ou clustering hierárquico seriam mais adequados. A alternativa A está incorreta porque K-Means funciona com dados contínuos. A alternativa C é parcialmente verdadeira (K precisa ser definido a priori), mas pode ser ajustado com métodos como o cotovelo. A alternativa D está incorreta: K-Means é geralmente mais rápido que DBSCAN. A alternativa E está incorreta porque valores faltantes podem ser tratados antes do agrupamento.

**Resposta: B.**

---

## onia-q027 · Questão 40 · Eixo 6 · mc · 10 pts

Em uma rede neural convolucional (CNN), qual é a função principal da camada de **pooling**?

**Alternativas**

- **A)** Aumentar a dimensionalidade da representação
- **B)** Extrair características de borda usando filtros
- **C)** Reduzir a dimensionalidade espacial, diminuindo parâmetros e controls overfitting
- **D)** Aplicar normalização nas ativações
- **E)** Combinar os feature maps de diferentes camadas convolucionais em um único vetor

**Resposta:** C

### Resolução

A alternativa C está correta porque a camada de pooling reduz a dimensionalidade espacial dos feature maps (por exemplo, de 224×224 para 112×112), diminuindo o número de parâmetros nas camadas subsequentes e controlando overfitting. Ao reduzir a resolução, o pooling também torna a representação mais robusta a pequenas translações na imagem. A alternativa A está incorreta porque pooling reduz, não aumenta, a dimensionalidade. A alternativa B descreve a função das camadas convolucionais, não do pooling. A alternativa D descreve batch normalization. A alternativa E descreve a operação de flatten, não pooling.

**Resposta: C.**

---

## onia-q028 · Questão 31 · Eixo 6 · mc · 10 pts

Em uma rede neural convolucional (CNN) para classificação de imagens médicas, o pesquisador observa que o modelo apresenta alta acurácia no treinamento (98%) mas acurácia baixa no teste (62%). Ele decide aplicar data augmentation com rotações aleatórias, flip horizontal e alterações de brilho. Qual das alternativas descreve CORRETAMENTE por que o data augmentation ajuda a reduzir esse problema?

**Alternativas**

- **A)** O data augmentation aumenta o tamanho físico do dataset, permitindo que a rede aprenda mais parâmetros.
- **B)** O data augmentation introduce variações artificiais nos dados de treinamento, fazendo com que a rede generalize melhor e não memorize exemplos específicos, reduzindo o overfitting.
- **C)** O data augmentation funciona como uma forma de regularização L2, penalizando pesos grandes durante o treinamento.
- **D)** O data augmentation normaliza as entradas, garantindo que cada imagem tenha média zero e variância um.
- **E)** O data augmentation substitui a necessidade de camadas de pooling, pois as transformações já reduzem a dimensionalidade.

**Resposta:** B

### Resolução

A alternativa B está correta porque o data augmentation introduz variações artificiais (rotações, flips, alterações de brilho) nos dados de treinamento, tornando o modelo mais robusto e impedindo que ele memorize exemplos específicos. Isso aumenta a variedade dos dados sem coletar novos exemplos reais, ajudando a reduzir overfitting. A alternativa A está incorreta porque data augmentation não aumenta o tamanho físico do dataset: as imagens originais permanecem as mesmas, apenas transformadas. A alternativa C está incorreta porque data augmentation não é regularização L2. A alternativa D descreve normalização (z-score). A alternativa E está incorreta porque pooling e augmentation são técnicas independentes.

**Resposta: B.**

---

## onia-q029 · Questão 62 · Eixo 5 · mc · 10 pts

Considere um problema de clusterização de clientes de uma loja online com base em comportamento de compra. O dataset contém 10.000 clientes com 15 features numéricas e 3 features categóricas.

**a)** Compare K-Means com DBSCAN para este problema. Em quais situações cada algoritmo seria mais adequado? Considere: forma dos clusters, presença de ruído, e necessidade de definir K previamente. (4 pts)

**b)** Explique como o método do cotovelo (elbow method) e o coeficiente de silhueta podem ser usados para determinar o número ideal de clusters no K-Means. (3 pts)

**c)** O pesquisador tem dúvidas sobre se deve padronizar (standardize) as features antes de aplicar K-Means. Explique por que a padronização é importante para algoritmos baseados em distância. (3 pts)

**Assinale a alternativa que sintetiza corretamente as respostas aos itens a), b) e c).**

**Alternativas**

- **A)** K-Means é mais adequado a clusters esféricos e de tamanhos semelhantes e exige definir K; DBSCAN encontra formas arbitrárias e detecta ruído sem definir K. O cotovelo escolhe K onde a inércia para de cair acentuadamente, e a silhueta é maximizada no K ideal. Padronizar é essencial porque o K-Means usa distância euclidiana e features com escalas diferentes dominariam o cálculo.
- **B)** DBSCAN é mais adequado a clusters esféricos e exige definir K; K-Means encontra formas arbitrárias sem definir K. O cotovelo é o ponto de maior inércia, e a silhueta deve ser minimizada. Padronizar não é necessário, pois K-Means é invariante à escala das features.
- **C)** K-Means é mais adequado quando há ruído e formas irregulares; DBSCAN exige K definido a priori. O cotovelo escolhe o K de menor inércia, e a silhueta mede a acurácia do agrupamento. Padronizar melhora apenas a velocidade do algoritmo.
- **D)** K-Means e DBSCAN são equivalentes quando os dados estão padronizados. O cotovelo e a silhueta são usados para o DBSCAN, não para o K-Means. Padronizar é importante para o DBSCAN porque ele usa distância, mas não para o K-Means.
- **E)** K-Means é preferível quando não se conhece o número de clusters; DBSCAN é preferível quando se deseja clusters esféricos. O cotovelo escolhe K maximizando a inércia, e a silhueta varia de 0 a 1. Padronizar é importante apenas quando há features categóricas.

**Resposta:** A

### Resolução

**a)** Comparação entre K-Means e DBSCAN:

| Critério | K-Means | DBSCAN |
|----------|---------|--------|
| Forma dos clusters | Funciona melhor com clusters **esféricos/convexos** de tamanhos semelhantes | Pode encontrar clusters de **qualquer forma** (arredondados, alongados, irregulares) |
| Presença de ruído | Não lida bem com ruído: todos os pontos são atribuídos a um cluster, mesmo outliers | **Detecta ruído naturalmente**: pontos que não pertencem a nenhum cluster são marcados como outlier |
| Definição de K | É **obrigatório** definir K **antes** de rodar | **Não precisa definir K**: o número de clusters é descoberto a partir de eps e min_samples |

**Quando usar cada um:** K-Means quando se sabe aproximadamente quantos clusters existem e espera-se formas regulares e tamanhos similares; DBSCAN quando não se conhece o número de clusters, há ruído/outliers ou os clusters podem ter formas arbitrárias.

**b)** O **método do cotovelo** roda o K-Means para K = 1..10 e calcula a **inércia** (soma das distâncias quadradas ao centro). Ao plotar inércia × K, procura-se o ponto onde a curva "dobra" como um cotovelo: onde adicionar um cluster não reduz significativamente a inércia. O **coeficiente de silhueta** mede quão similar um ponto é ao seu próprio cluster em comparação com os outros, variando de −1 a 1 (1 = bem dentro do cluster; 0 = fronteira; −1 = cluster errado). O melhor K maximiza a silhueta média.

**c)** O K-Means usa **distância euclidiana**: se as features têm escalas muito diferentes (renda de 1.000 a 100.000 e idade de 18 a 80), a feature de maior escala **domina** o cálculo e as demais são praticamente ignoradas. Padronizar (média 0, desvio padrão 1) garante que cada feature contribua proporcionalmente.

**Resposta: A.**

---

## onia-q030 · Questão 43 · Eixo 5 · mc · 10 pts

Um engenheiro de machine learning está treinando um modelo de classificação para identificar fraudes em transações financeiras. O dataset possui 99% de transações legítimas e 1% de fraudes. Ele testa quatro abordagens de classificação: (i) um modelo que sempre prediz "legítimo", (ii) um modelo que sempre prediz "fraude", (iii) um classificador balanceado com F1-Score otimizado, e (iv) um classificador com limiar de decisão ajustado para maximizar o recall. Qual das abordagens é mais adequada para este problema e por quê?

**Alternativas**

- **A)** Abordagem (i), pois prediz corretamente 99% das vezes, resultando em alta acurácia.
- **B)** Abordagem (ii), pois detecta todas as fraudes, embora gere muitos falsos positivos.
- **C)** Abordagem (iii), pois equilibra precisão e recall, minimizando tanto falsos positivos quanto falsos negativos de forma balanceada.
- **D)** Abordagem (iv), pois maximiza a detecção de fraudes (recall), o que é crítico quando o custo de uma fraude não detectada é muito alto, mesmo que isso gere mais falsos positivos.
- **E)** Abordagem (i), pois em problemas desbalanceados o melhor é sempre predizer a classe majoritária.

**Resposta:** D

### Resolução

A alternativa D está correta porque o problema é de detecção de fraude, onde o custo de uma fraude não detectada é muito alto. Maximizar o recall assegura que a maior proporção de fraudes verdadeiras seja detectada, mesmo que isso gere mais falsos positivos (transações legítimas sinalizadas). A alternativa A está incorreta porque um modelo que sempre prediz "legítimo" tem 99% de acurácia mas não detecta nenhuma fraude. A alternativa B gera muitos falsos positivos e não é prática. A alternativa C é boa, mas não maximiza recall. A alternativa E está incorreta porque predizer sempre a classe majoritária não resolve o problema.

**Resposta: D.**

---

## onia-q031 · Questão 84 · Eixo 5 · mc · 10 pts

Em um concurso de machine learning, dois times estão competindo para resolver um problema de classificação de imagens médicas. O **Time A** usa um único modelo de Random Forest com 500 árvores. O **Time B** usa um ensemble com 3 modelos diferentes: Random Forest, SVM e Rede Neural, combinando suas previsões.

**a)** Explique como funciona a técnica de **hard voting** (votação por maioria) e aplique-a se as previsões para uma imagem são: RF → "maligno", SVM → "benigno", Rede Neural → "maligno". (3 pts)

**b)** Explique como funciona a técnica de **soft voting** (votação ponderada pelas probabilidades) e explique em quais situações ela é superior ao hard voting. (3 pts)

**c)** O Time B decide usar **stacking** em vez de voting. Explique como o stacking funciona e qual é a principal diferença em relação ao voting. (4 pts)

**Assinale a alternativa que sintetiza corretamente as respostas aos itens a), b) e c).**

**Alternativas**

- **A)** No hard voting, cada modelo vota e vence a maioria: com RF e rede neural dizendo "maligno" e SVM "benigno", a resposta é "maligno". No soft voting, promediam-se as probabilidades, sendo superior quando os modelos são bem calibrados. No stacking, um meta-modelo aprende a combinar as previsões, em vez de usar uma regra fixa.
- **B)** No hard voting, somam-se as probabilidades e vence a maior soma: a resposta é "benigno". No soft voting, cada modelo vota e vence a maioria, sendo superior quando há empate. No stacking, a média das previsões substitui os modelos base, sem aprendizado.
- **C)** No hard voting, cada modelo vota e vence a maioria: a resposta é "maligno". No soft voting, usa-se apenas o voto do modelo mais confiante, sendo superior quando um modelo é claramente melhor. No stacking, treina-se um meta-modelo que aprende a combinar as previsões, mas só funciona com dois modelos base.
- **D)** No hard voting, vence a minoria: a resposta é "benigno". No soft voting, a média das probabilidades é sempre pior que o hard voting. No stacking, aplica-se bagging aos modelos base.
- **E)** No hard voting, cada modelo vota e vence a maioria: a resposta é "maligno". No soft voting, promediam-se as probabilidades, sendo superior quando os modelos são bem calibrados. No stacking, o meta-modelo é treinado nas mesmas previsões de treino, sem validação, o que o torna idêntico ao voting.

**Resposta:** A

### Resolução

**a) Hard Voting (Votação por Maioria)**

O hard voting é uma técnica de ensemble em que cada modelo faz uma previsão (voto) para a classe de uma amostra, e a classe com o maior número de votos é escolhida.

**Aplicação no exemplo:**
- Random Forest → "maligno"
- SVM → "benigno"
- Rede Neural → "maligno"

Contagem: "maligno" = 2 votos, "benigno" = 1 voto. **Resultado: "maligno".**

**b) Soft Voting (Votação pelas Probabilidades)**

No soft voting, cada modelo fornece a probabilidade estimada para cada classe; a previsão final é a classe com a maior média das probabilidades. Exemplo: RF 90% maligno, SVM 40% maligno, Rede Neural 85% maligno → média de 71,7% para maligno contra 28,3% para benigno → "maligno". É superior ao hard voting quando os modelos têm confianças diferentes e probabilidades bem calibradas, pois aproveita essa informação em vez de só contar votos.

**c) Stacking**

No stacking, treina-se um **meta-modelo** (blender/meta-learner) que aprende a combinar as previsões dos modelos base: (1) treinam-se os modelos base; (2) cada um prediz um conjunto de validação (ou via cross-validation); (3) essas previsões viram features de entrada do meta-modelo; (4) o meta-modelo aprende a combinação final. **Diferença principal:** no voting a combinação é uma regra fixa (maioria ou média); no stacking o meta-modelo **aprende** a melhor forma de combinar, podendo explorar padrões mais complexos, ao custo de mais complexidade e risco de overfitting.

**Resposta: A.**

---

## onia-q032 · Questão 97 · Eixo 7 · mc · 10 pts

Em uma GAN (Generative Adversarial Network), o discriminador pode se tornar muito forte em relação ao gerador.

**a)** O que acontece quando o discriminador overfita durante o treinamento de uma GAN? (3 pts)

**b)** Nomeie e explique duas técnicas utilizadas para evitar o overfitting do discriminador. (4 pts)

**c)** Qual é o equilíbrio ideal entre gerador e discriminador no final do treinamento de uma GAN? (3 pts)

**Assinale a alternativa que sintetiza corretamente as respostas aos itens a), b) e c).**

**Alternativas**

- **A)** Quando o discriminador overfita, ele distingue reais de falsas com facilidade demais, os gradientes para o gerador ficam pequenos e o treinamento instabiliza ou colapsa. Duas técnicas são label smoothing e treinar o discriminador por menos épocas ou passos. O equilíbrio ideal é D(x) ≈ 0,5, quando o discriminador não distingue e o gerador produz amostras realistas (ponto de Nash).
- **B)** Quando o discriminador overfita, ele passa a gerar amostras ele mesmo, tornando o gerador redundante. Duas técnicas são aumentar o número de camadas do discriminador e treiná-lo até convergência. O equilíbrio ideal é o discriminador com acurácia de 100%.
- **C)** Quando o discriminador overfita, o gerador recebe gradientes grandes e melhora mais rápido. Duas técnicas são reduzir o dataset e aumentar a taxa de aprendizado do discriminador. O equilíbrio ideal é o gerador dominar o discriminador.
- **D)** Quando o discriminador overfita, a perda do gerador sempre diminui, mas o treinamento fica lento. Duas técnicas são dropout e batch normalization no gerador. O equilíbrio ideal é o discriminador com acurácia próxima de 0,5, mas por instabilidade, não por qualidade das amostras.
- **E)** Quando o discriminador overfita, o mode collapse do discriminador é o único problema. Duas técnicas são congelar o gerador e usar mais dados reais. O equilíbrio ideal ocorre quando a perda do gerador é zero e a do discriminador é máxima.

**Resposta:** A

### Resolução

**a) Overfitting do Discriminador em GANs**

Quando o discriminador overfita, ele se torna **perfeito em distinguir** amostras reais de falsas. Consequências: (1) **gradientes que desaparecem** — se o discriminador é perfeito, ele fornece gradientes muito pequenos ou nulos ao gerador; (2) **treinamento instável** — o gerador não recebe feedback útil; (3) **colapso do gerador** — ele pode parar de aprender ou gerar sempre as mesmas amostras (mode collapse). Em resumo, se o discriminador é forte demais, o gerador não aprende a enganá-lo e a GAN falha.

**b) Duas Técnicas para Evitar Overfitting do Discriminador**

1. **Label Smoothing:** em vez de rótulos binários (0/1), usa-se 0,1/0,9. O discriminador não fica superconfiante e mantém gradientes úteis para o gerador.
2. **Menos épocas/passos para o discriminador:** treiná-lo por poucas épocas (ou um passo de gradiente) antes de atualizar o gerador evita que ele se ajuste demais aos dados atuais. Alternativa relacionada: arquitetura mais simples (menos parâmetros).

**c) Equilíbrio Ideal**

O equilíbrio ideal é quando o discriminador responde com probabilidade próxima de **0,5** para amostras reais e falsas: o gerador produz amostras indistinguíveis dos dados reais e o discriminador não tem vantagem sobre adivinhação. Matematicamente, D(x) ≈ 0,5 para todo x — o **ponto de Nash** do jogo adversarial, onde nenhum dos dois melhora unilateralmente.

**Resposta: A.**

---

## onia-q033 · Questão 76 · Eixo 5 · mc · 10 pts

Em um hospital, pesquisadores querem criar um modelo para identificar se um tumor é maligno ou benigno a partir de exames de imagem. Dois abordagens são propostas:

- **Modelo A:** Aprende diretamente a fronteira de decisão entre "maligno" e "benigno" a partir de dados rotulados.
- **Modelo B:** Aprende a distribuição estatística dos pixels de tumores malignos e benignos separadamente, e usa o Teorema de Bayes para classificar novos casos.

**a)** Identifique qual modelo é discriminativo e qual é generativo. Justifique em uma frase cada. (3 pts)

**b)** Qual dos dois modelos é capaz de gerar novas imagens de tumores sintéticos? Explique por quê. (3 pts)

**c)** Em geral, modelos discriminativos apresentam melhor acurácia de classificação que modelos generativos. Explique uma razão teórica para isso. (2 pts)

**d)** Cite um exemplo de modelo generativo e um exemplo de modelo discriminativo amplamente utilizados na prática. (2 pts)

**Assinale a alternativa que sintetiza corretamente as respostas aos itens a), b), c) e d).**

**Alternativas**

- **A)** Modelo A é discriminativo (modela P(classe|dados)) e Modelo B é generativo (modela P(dados|classe) e usa Bayes). Apenas B pode gerar imagens sintéticas, pois aprendeu a distribuição dos dados e pode amostrar dela. Discriminativos tendem a ter melhor acurácia porque concentram a capacidade na fronteira de decisão. Exemplos: generativo Naive Bayes ou GAN; discriminativo regressão logística ou SVM.
- **B)** Modelo A é generativo (modela P(dados|classe)) e Modelo B é discriminativo (usa Bayes). Apenas A pode gerar imagens, pois aprendeu a fronteira. Generativos têm melhor acurácia porque modelam mais informação. Exemplos: generativo SVM; discriminativo GAN.
- **C)** Modelo A é discriminativo e Modelo B é generativo. Ambos podem gerar imagens sintéticas com a mesma qualidade. Discriminativos têm melhor acurácia porque o Teorema de Bayes é sempre ótimo. Exemplos: generativo regressão logística; discriminativo Naive Bayes.
- **D)** Modelo A é generativo e Modelo B é discriminativo. Nenhum dos dois pode gerar imagens. Generativos têm melhor acurácia porque a verossimilhança é um critério mais forte. Exemplos: generativo SVM; discriminativo GMM.
- **E)** Modelo A é discriminativo e Modelo B é generativo. Apenas B pode gerar imagens. Discriminativos têm melhor acurácia porque a regra de Bayes exige mais dados. Exemplos: generativo k-NN; discriminativo Naive Bayes.

**Resposta:** A

### Resolução

**a)** **Modelo A é discriminativo:** aprende diretamente a fronteira de decisão, modelando P(classe | dados), sem se preocupar com como os dados foram gerados. **Modelo B é generativo:** aprende a distribuição de cada classe, modelando P(dados | classe), e usa o Teorema de Bayes para obter P(classe | dados).

**b)** O **Modelo B (generativo)** pode gerar imagens sintéticas: como aprende a distribuição dos pixels de cada classe, pode **amostrar** dessa distribuição. O discriminativo só separa classes e não tem informação sobre como os dados são gerados.

**c)** Discriminativos focam **exclusivamente** na fronteira de decisão e não gastam capacidade modelando aspectos irrelevantes para a classificação; generativos precisam modelar toda a distribuição, introduzindo erros adicionais.

**d)** Exemplos: **generativo** Naive Bayes, GMM, GAN, VAE; **discriminativo** regressão logística, SVM, redes neurais para classificação, Random Forest.

**Resposta: A.**

---

## onia-q034 · Questão 26 · Eixo 6 · mc · 10 pts

Durante o treinamento de uma rede neural profunda com backpropagation, os gradientes nas primeiras camadas se tornam extremamente pequenos (da ordem de $10^{-7}$), enquanto os gradientes nas últimas camadas permanecem em ordem adequada. Qual fenômeno está ocorrendo e qual das seguintes técnicas NÃO é uma solução eficaz para mitigá-lo?

**Alternativas**

- **A)** Utilizar a inicialização He (He et al.) para os pesos da rede, adequada para camadas com ativação ReLU.
- **B)** Substituir a ativação sigmoid/tanh por ativações do tipo ReLU, que mantêm o gradiente constante (igual a 1) para valores positivos.
- **C)** Aplicar Batch Normalization após cada camada para manter as distribuições de ativação estáveis ao longo do treinamento.
- **D)** Aumentar significativamente a taxa de aprendizado para forçar atualizações maiores nas primeiras camadas.
- **E)** Utilizar arquiteturas com conexões residuais (skip connections), como nas ResNets, que permitem que o gradiente flua diretamente para camadas anteriores.

**Resposta:** D

### Resolução

A alternativa D é a que NÃO é eficaz, pois aumentar a taxa de aprendizado pode causar divergência do treinamento: os pesos podem oscilar excessivamente ou explodir, piorando o problema em vez de resolvê-lo. As demais alternativas são eficazes: (A) inicialização He mantém a variância das ativações adequada; (B) ReLU mantém gradiente constante para valores positivos; (C) batch normalization estabiliza as distribuições de ativação; (E) skip connections permitem que o gradiente flua diretamente para camadas anteriores, contornando o vanishing gradient.

**Resposta: D.**

---

## onia-q035 · Questão 27 · Eixo 6 · mc · 10 pts

Um pesquisador deseja classificar sentimentos de tweets em português usando BERT pré-treinado.

**a)** Descreva as 3 etapas principais do fine-tuning de BERT para uma tarefa de classificação de texto. (4 pts)

**b)** Qual token especial do BERT é utilizado para a classificação e por quê? (3 pts)

**c)** O pesquisador tem 3 opções: (i) treinar apenas a camada de classificação, (ii) fine-tuning das últimas 4 camadas + classificador, (iii) fine-tuning completo. Qual é a ordem recomendada de complexidade computacional (menor para maior) e qual é a mais adequada para um dataset pequeno de 1000 tweets? (3 pts)

**Assinale a alternativa que sintetiza corretamente as respostas aos itens a), b) e c).**

**Alternativas**

- **A)** As etapas são tokenização WordPiece, processamento pelo BERT pré-treinado e classificação sobre o [CLS] com uma camada densa. O [CLS] agrega o contexto da sequência via atenção. A ordem de complexidade é (i) < (ii) < (iii), e para 1000 tweets recomenda-se (ii), que adapta parte das camadas com menor risco de overfitting que o fine-tuning completo.
- **B)** As etapas são tokenização, pré-treinamento do zero e classificação. O token usado é o [SEP], pois marca o fim da sequência. A ordem é (iii) < (ii) < (i), e para 1000 tweets recomenda-se (iii), pois mais treinamento sempre ajuda.
- **C)** As etapas são tokenização, processamento e classificação. O token usado é o [MASK], que representa a classe. A ordem é (i) < (ii) < (iii), e para 1000 tweets recomenda-se (i), pois qualquer ajuste das camadas do BERT causa overfitting.
- **D)** As etapas são embedding estático, pooling e softmax. O token usado é o primeiro token da sentença, que é sempre o [CLS] por convenção da tokenização. A ordem é (ii) < (i) < (iii), e recomenda-se (ii) porque o [CLS] precisa ser retreinado.
- **E)** As etapas são tokenização, fine-tuning do BERT e classificação. O token usado é o [CLS]. A ordem é (i) < (ii) < (iii), e para 1000 tweets recomenda-se (iii), pois o domínio dos tweets é muito diferente do corpus do BERT e é preciso ajustar tudo.

**Resposta:** A

### Resolução

**a)** As 3 etapas principais do fine-tuning de BERT para classificação:

1. **Tokenização:** o texto é dividido em tokens WordPiece; [CLS] e [SEP] são adicionados e as sequências são padded ou truncadas para um tamanho fixo.
2. **Inferência com BERT:** os tokens passam pelo BERT pré-treinado, que gera um hidden state por token; o hidden state do [CLS] é extraído como representação da sequência.
3. **Classificação:** o hidden state do [CLS] passa por uma camada densa (softmax/sigmoid); no fine-tuning, os pesos do BERT (e/ou parte deles) e do classificador são atualizados com os dados rotulados.

**b)** O token é o **[CLS]** (classification): o pré-treinamento faz seu hidden state representar a **informação agregada de toda a sequência**, absorvida via attention bidirecional, o que o torna ideal para tarefas de classificação.

**c)** Ordem de complexidade (menor para maior): **(i) < (ii) < (iii)**. Para 1000 tweets, a mais adequada é a **(ii)**: (i) pode ser insuficiente para adaptar ao domínio dos tweets em português; (iii) pode causar overfitting com poucos dados; (ii) adapta as representações mais específicas sem expor o modelo a overfitting excessivo.

**Resposta: A.**

---

## onia-q036 · Questão 72 · Eixo 3 · mc · 10 pts

Em um projeto de machine learning, o engenheiro de features precisa decidir entre usar feature selection e feature extraction para reduzir a dimensionalidade do dataset.

**a)** Explique a diferença entre feature selection e feature extraction. Cite um exemplo de técnica para cada abordagem. (4 pts)

**b)** Em quais situações a feature selection é preferível à feature extraction? Considere a interpretabilidade do modelo e a natureza dos dados. (3 pts)

**c)** Explique o problema da maldição da dimensionalidade (curse of dimensionality) e por que a redução de dimensionalidade é importante para algoritmos baseados em distância como o k-NN. (3 pts)

**Assinale a alternativa que sintetiza corretamente as respostas aos itens a), b) e c).**

**Alternativas**

- **A)** Feature selection escolhe um subconjunto das features originais (ex.: forward selection), preservando o significado; feature extraction cria novas features combinadas (ex.: PCA), podendo perder interpretabilidade. Selection é preferível quando interpretabilidade importa e as features originais já são informativas. A maldição da dimensionalidade faz as distâncias convergirem em altas dimensões, inutilizando o k-NN, e reduzir dimensões devolve discriminação.
- **B)** Feature selection cria novas features (ex.: PCA); feature extraction escolhe um subconjunto (ex.: forward selection). Extraction é sempre preferível por ser mais interpretável. A maldição da dimensionalidade ocorre em baixas dimensões, e reduzir dimensões piora o k-NN.
- **C)** Ambas fazem a mesma coisa, apenas com nomes diferentes. A selection é preferível quando o modelo é não supervisionado. A maldição da dimensionalidade é apenas o aumento do custo computacional, e a redução não afeta o k-NN.
- **D)** Feature selection usa transformações lineares e extraction usa filtros estatísticos. Extraction é preferível quando a interpretabilidade é prioridade. A maldição da dimensionalidade é resolvida apenas aumentando o número de amostras, e o k-NN é imune a ela.
- **E)** Feature selection remove amostras outliers e extraction remove features correlacionadas. A selection é preferível para reduzir custo de medição, mas nunca por interpretabilidade. A maldição da dimensionalidade torna o k-NN mais rápido, mas menos preciso.

**Resposta:** A

### Resolução

**a)** **Feature Selection:** seleciona um **subconjunto** das features originais, descartando as menos relevantes; as escolhidas mantêm seu significado. Exemplo: Forward Selection. **Feature Extraction:** cria **novas features** combinando as originais matematicamente; podem perder interpretabilidade. Exemplo: PCA.

**b)** Selection é preferível quando: **interpretabilidade importa** (explicar quais variáveis influenciam a decisão, ex.: diagnóstico médico); as features originais já são informativas e independentes; menos features reduzem custo de medição em produção; quer-se evitar componentes artificiais introduzidos pela extração.

**c)** A **maldição da dimensionalidade** é o fenômeno em que, com mais dimensões, o espaço fica cada vez mais "esparso" e as distâncias entre pontos convergem para valores praticamente iguais. Para o **k-NN**: a distância euclidiana entre qualquer par de pontos fica quase a mesma em muitas dimensões, tornando "vizinho mais próximo" inútil, pois não distingue pontos realmente próximos de distantes. A redução de dimensionalidade (ex.: PCA) mantém as dimensões mais relevantes e restaura a discriminação.

**Resposta: A.**

---

## onia-q037 · Questão 46 · Eixo 5 · mc · 10 pts

Um engenheiro está treinando um modelo de regressão para prever preços de imóveis. Ele observa que o erro médio quadrático (MSE) diminui consistentemente tanto no treinamento quanto na validação ao longo das épocas, mas a taxa de diminuição na validação começa a estagnar após a época 50, enquanto no treinamento continua caindo. Qual das seguintes estratégias é MAIS eficaz para evitar que o modelo comece a overfitar a partir desse ponto?

**Alternativas**

- **A)** Aumentar a taxa de aprendizado para acelerar a convergência e ultrapassar o platô.
- **B)** Implementar early stopping, interrompendo o treinamento quando a métrica de validação não melhora por um número pré-definido de épocas (patience).
- **C)** Adicionar mais camadas ocultas à rede neural para aumentar a capacidade do modelo.
- **D)** Aumentar o tamanho do batch de treinamento para estabilizar os gradientes.
- **E)** Remover a camada de regularização atual, pois ela está impedindo o modelo de aprender padrões mais complexos.

**Resposta:** B

### Resolução

A alternativa B está correta porque o early stopping interrompe o treinamento quando a métrica de validação não melhora por um número pré-definido de épocas (patience), evitando que o modelo comece a overfitar. A alternativa A está incorreta porque aumentar o learning rate pode causar oscilação ou divergência. A alternativa C está incorreta porque adicionar mais camadas aumenta a capacidade do modelo, piorando o overfitting. A alternativa D não é a mais eficaz: batch size maior não evita overfitting. A alternativa E está incorreta porque remover a regularização pioraria o overfitting.

**Resposta: B.**

---

## onia-q038 · Questão 70 · Eixo 3 · mc · 10 pts

Qual das opções abaixo descreve corretamente a diferença entre **standardization** (z-score) e **normalization** (min-max)?

**Alternativas**

- **A)** Standardization transforma os dados para ter média 0 e variância 1; normalization redimensiona os dados para o intervalo [0, 1]
- **B)** Standardization preserva a distribuição original dos dados; normalization altera a distribuição para uma normal
- **C)** Standardization é usado apenas para variáveis categóricas; normalization é usado apenas para variáveis numéricas
- **D)** Ambos produzem exatamente o mesmo resultado quando os dados não têm outliers
- **E)** Standardization é mais sensível a outliers que normalization, pois utiliza a média e o desvio padrão dos dados

**Resposta:** A

### Resolução

A alternativa A está correta porque a standardization (z-score) transforma os dados para ter média 0 e desvio padrão 1, usando z = (x − μ)/σ. A normalization (min-max) redimensiona os dados para [0, 1] usando (x − x_min)/(x_max − x_min). A alternativa B está incorreta porque a standardization também altera a escala, e a normalization não torna a distribuição normal. A alternativa C está incorreta porque ambas são usadas para variáveis numéricas. A alternativa D está incorreta porque produzem resultados diferentes mesmo sem outliers. A alternativa E é falsa: normalization é mais sensível a outliers porque depende de x_min e x_max.

**Resposta: A.**

---

## onia-q039 · Questão 63 · Eixo 6 · mc · 10 pts

Durante o treinamento de uma rede neural profunda para classificação de texto, o pesquisador observa que os gradientes da primeira camada ficam extremamente grandes (exploding gradient), causando divergência do treinamento.

**a)** Explique o que é o problema de exploding gradient e por que ele é mais comum em redes profundas ou RNNs. (3 pts)

**b)** Nomeie e explique duas técnicas utilizadas para mitigar o problema de exploding gradient. (4 pts)

**c)** Explique a diferença entre gradient clipping por valor (value clipping) e gradient clipping por norma (norm clipping). Qual é a abordagem mais comumente usada e por quê? (3 pts)

**Assinale a alternativa que sintetiza corretamente as respostas aos itens a), b) e c).**

**Alternativas**

- **A)** Exploding gradient é o crescimento exponencial do gradiente pelo produto repetido de Jacobianos maiores que 1, comum em redes profundas e RNNs por reutilizar pesos no tempo. Duas técnicas: gradient clipping e inicialização adequada (Xavier/He). Norm clipping limita a norma do vetor preservando sua direção, enquanto value clipping limita cada componente e pode distorcer a direção; norm clipping é mais usada por isso.
- **B)** Exploding gradient é o decaimento exponencial do gradiente, comum porque muitos pesos são menores que 1. Duas técnicas: batch normalization e dropout. Value clipping preserva a direção do gradiente e por isso é a mais usada.
- **C)** Exploding gradient ocorre quando a perda é muito pequena, comum em redes rasas. Duas técnicas: aumentar a taxa de aprendizado e remover o clipping. Norm clipping limita cada componente e distorce a direção, sendo por isso a menos usada.
- **D)** Exploding gradient é sinônimo de vanishing gradient em RNNs. Duas técnicas: LSTM e skip connections. Value clipping e norm clipping são idênticos quando o threshold é 1.
- **E)** Exploding gradient é causado por dados ruidosos, comum em CNNs. Duas técnicas: label smoothing e early stopping. Norm clipping limita cada componente; value clipping limita a norma; value é a mais usada.

**Resposta:** A

### Resolução

**a)** O **exploding gradient** ocorre quando os gradientes crescem exponencialmente durante o backpropagation, ficando extremamente grandes: os pesos se atualizam de forma descontrolada e o treinamento diverge (a perda cresce). É mais comum em redes profundas e RNNs porque o gradiente é o produto de muitos termos da regra da cadeia: se cada termo tem norma maior que 1, o produto explode; em RNNs os mesmos pesos se repetem em cada passo de tempo, multiplicando o efeito.

**b)** Duas técnicas: **1. Gradient Clipping** limita a magnitude máxima do gradiente a um threshold, sem alterar sua direção; **2. Inicialização adequada (Xavier/Glorot ou He)** ajusta a escala dos pesos iniciais, mantendo gradientes em escala razoável.

**c)** **Value clipping** limita cada componente do gradiente individualmente (ex.: threshold 5 e gradiente [3, 7, −2] → [3, 5, −2]). **Norm clipping** limita a norma do vetor como um todo: se a norma excede o threshold, todo o vetor é escalado proporcionalmente (threshold 5 e norma 10 → divide tudo por 2), preservando a **direção**. A mais usada é a **por norma**, porque preserva a direção do gradiente; value clipping pode distorcer a direção da atualização.

**Resposta: A.**

---

## onia-q040 · Questão 11 · Eixo 6 · mc · 10 pts

Um pesquisador tem um dataset de apenas 200 imagens de tumores raros e deseja usar uma ResNet50 pré-treinada no ImageNet para classificar tumores benignos vs. malignos. Considere as duas abordagens principais de transfer learning: (i) feature extraction e (ii) fine-tuning. Explique:

**a)** O que é congelado e o que é treinado na abordagem de feature extraction? (3 pts)

**b)** Na abordagem de fine-tuning, quais camadas são tipicamente treinadas? (3 pts)

**c)** Considerando que o dataset é pequeno (200 imagens) e o domínio (imagens médicas) é diferente do ImageNet, qual abordagem é mais recomendada e por quê? (4 pts)

**Assinale a alternativa que sintetiza corretamente as respostas aos itens a), b) e c).**

**Alternativas**

- **A)** Na feature extraction, a base convolucional da ResNet50 fica congelada e só a nova camada de classificação é treinada; no fine-tuning, treinam-se as últimas camadas convolucionais e o classificador (às vezes tudo, com learning rate baixo). Com 200 imagens de domínio diferente, feature extraction é preferível para evitar overfitting, embora fine-tuning das últimas camadas com LR baixo possa ajudar com regularização.
- **B)** Na feature extraction, todas as camadas são treinadas; no fine-tuning, nenhuma. Com 200 imagens, fine-tuning completo é o mais recomendado porque atualiza todo o modelo para o novo domínio.
- **C)** Na feature extraction, congela-se apenas a camada de classificação; no fine-tuning, congela-se a base convolucional. Com 200 imagens, fine-tuning é preferível porque o domínio é diferente.
- **D)** Feature extraction e fine-tuning são sinônimos em transfer learning. Com 200 imagens, tanto faz qual usar. O domínio diferente torna irrelevante qualquer peso do ImageNet.
- **E)** Na feature extraction, congela-se a base e treina-se o classificador; no fine-tuning, treina-se a base e congela-se o classificador. Com 200 imagens, o fine-tuning é preferível porque congela a parte que importa.

**Resposta:** A

### Resolução

**a) Feature extraction:** a base convolucional da ResNet50 fica **congelada** (pesos não atualizados; atua como extratora fixa de características) e treina-se apenas a **nova camada de classificação** (uma ou duas camadas densas + softmax), do zero.

**b) Fine-tuning:** tipicamente treinam-se as **últimas camadas convolucionais** (representações mais específicas) e a **nova camada de classificação**; às vezes todas as camadas, com learning rate muito baixa para não degradar as primeiras (que aprendem padrões genéricos como bordas e texturas).

**c)** Para 200 imagens de tumores, a mais recomendada é **feature extraction**: (1) o dataset é pequeno, e fine-tuning atualizaria muitos parâmetros, com alto risco de overfitting; (2) embora o domínio seja diferente, as primeiras camadas da ResNet50 aprendem padrões visuais universais úteis; (3) é mais rápido e usa menos memória. Um fine-tuning das últimas camadas com LR baixo pode ser tentado com regularização.

**Resposta: A.**

---

## onia-q041 · Questão 88 · Eixo 5 · mc · 10 pts

Uma empresa de segurança financeira precisa detectar transações fraudulentas em tempo real. As fraudes representam apenas 0,1% das transações. O time de ML precisa projetar um pipeline completo de detecção de anomalias.

**a)** Explique por que a acurácia (accuracy) é uma métrica enganosa para este problema e quais métricas alternativas seriam mais adequadas. (3 pts)

**b)** Descreva uma abordagem de detecção de anomalias baseada em autoencoders: como o modelo é treinado e como ele identifica uma transação como fraudulenta. (4 pts)

**c)** Proponha uma estratégia de balanceamento de classes (dado que fraudes são 0,1% dos dados) e explique pelo menos uma técnica de oversampling e uma de undersampling. (3 pts)

**Alternativas**

- **A)** (a) Acurácia, pois pondera igualmente fraudes e transações normais; (b) treinar o autoencoder com transações normais e fraudulentas e sinalizar fraude quando o erro de reconstrução for baixo; (c) aplicar apenas undersampling aleatório da classe majoritária.
- **B)** (a) Precisão, recall, F1 e AUC-ROC, pois a acurácia é dominada pela classe majoritária; (b) treinar o autoencoder apenas com transações normais e sinalizar fraude quando o erro de reconstrução superar um limiar; (c) combinar SMOTE (oversampling) com undersampling da classe majoritária.
- **C)** (a) Acurácia e matriz de confusão; (b) treinar o autoencoder com fraudes na entrada e transações normais como alvo; (c) aplicar apenas random oversampling por duplicação.
- **D)** (a) Apenas recall, pois é a única métrica que importa; (b) treinar o autoencoder com todas as transações e sinalizar fraude quando o erro de reconstrução for baixo; (c) aplicar apenas SMOTE.
- **E)** (a) Especificidade, pois mede a classe majoritária; (b) dispensar o autoencoder e usar regressão logística, pois anomalias não podem ser detectadas sem rótulos; (c) remover as fraudes duplicadas do dataset.

**Resposta:** B

### Resolução

**a) Por que a Acurácia é Enganosa**

A acurácia (accuracy) é enganosa quando as classes são **muito desbalanceadas**, como neste caso em que fraudes representam apenas 0,1% das transações.

**Exemplo:** Se um modelo classifica todas as transações como "não fraude", ele terá 99,9% de acurácia (pois 99,9% realmente não são fraudes), mas **não detectaria nenhuma fraude** — que é exatamente o que o sistema deveria fazer!

**Métricas alternativas mais adequadas:**
- **Precisão (Precision):** Quantas das transações marcadas como fraude realmente são fraude?
- **Recall (Sensibilidade):** Quantas fraudes reais o modelo conseguiu detectar?
- **F1-Score:** Média harmônica entre precisão e recall.
- **AUC-ROC:** Área sob a curva ROC, mede a capacidade de discriminação.
- **Matriz de confusão:** Mostra verdadeiros positivos, falsos positivos, verdadeiros negativos e falsos negativos.

**b) Detecção de Anomalias com Autoencoders**

Um autoencoder é uma rede neural treinada para **reconstruir sua entrada**. Ele comprime a entrada em uma representação latente (codificação) e depois tenta reconstruí-la.

**Treinamento:** O autoencoder é treinado apenas com transações **normais** (não fraudulentas). Ele aprende a reconstruir transações normais com baixo erro. A rede tem uma estrutura de garrafa (bottleneck) que a força a aprender uma representação comprimida das transações normais.

**Identificação de fraude:** Quando uma transação fraudulenta é passada pelo autoencoder, o erro de reconstrução será **muito alto**, porque o modelo nunca viu esse tipo de anomalia durante o treinamento. Define-se um limiar (threshold) de erro: se o erro de reconstrução for maior que o limiar, a transação é classificada como fraude.

**Exemplo:** Se o erro médio de reconstrução para transações normais é 0,02, e uma transação tem erro de reconstrução 0,15, ela é provavelmente fraudulenta.

**c) Estratégia de Balanceamento de Classes**

Com fraudes representando apenas 0,1% dos dados, é necessário balancear as classes para que o modelo aprenda a detectar fraudes.

**Técnicas de Oversampling (aumentar a classe minoritária):**
- **SMOTE (Synthetic Minority Over-sampling Technique):** Cria novas amostras sintéticas da classe minoritária (fraudes) combinando amostras reais existentes de forma interpolada. Por exemplo, se fraude A tem característica X=2 e fraude B tem X=4, o SMOTE pode criar uma fraude sintética com X=3.

**Técnicas de Undersampling (reduzir a classe majoritária):**
- **Random Undersampling:** Remove aleatoriamente amostras da classe majoritária (transações normais) até que as classes estejam balanceadas. Por exemplo, se há 10.000 transações normais e 10 fraudes, pode-se reduzir para 1.000 transações normais e 10 fraudes.

**Observação:** Uma abordagem comum é combinar ambas (oversampling da minoritária + undersampling da majoritária) para obter o melhor resultado.
**Comparando as alternativas:** A está incorreta porque a acurácia engana, o erro de reconstrução de uma fraude é alto (não baixo) e o undersampling sozinho descarta informação. C está incorreta porque inverte entrada e alvo do autoencoder e porque duplicar amostras da minoria não diversifica. D está incorreta porque recall isolado é parcial e porque sinalizar erro baixo detectaria o normal, não a fraude. E está incorreta porque especificidade mede a maioria e porque o autoencoder é justamente a abordagem não supervisionada adequada. **Logo, B.**

---

## onia-q042 · Questão 59 · Eixo 5 · mc · 10 pts

No algoritmo K-Means, qual das afirmações abaixo é VERDADEIRA sobre os critérios de convergência?

**Alternativas**

- **A)** O algoritmo sempre converge para o ótimo global independentemente dos centróides iniciais
- **B)** O algoritmo converge quando os centróides deixam de mudar entre iterações (ou a mudança é inferior a um limiar pré-definido)
- **C)** O algoritmo converge quando o número de clusters atinge o valor K escolhido
- **D)** O algoritmo converge quando todos os pontos estão no mesmo cluster
- **E)** O algoritmo converge quando a soma das distâncias intra-cluster atinge o mínimo global, garantindo assim o ótimo global.

**Resposta:** B

### Resolução

O K-Means minimiza a variância intra-cluster alternando atribuição e atualização dos centróides. Como o custo não aumenta a cada passo e o número de partições é finito, o algoritmo termina; na prática, quando os centróides param de mudar (ou mudam menos que um limiar), a atribuição se estabiliza e o processo convergiu.

A está incorreta: o resultado depende dos centróides iniciais e pode ser um mínimo local. C está incorreta: o número de clusters é fixado antes, não é critério de convergência. D é absurda: um único cluster colapsa o modelo. E está incorreta: o algoritmo converge para um mínimo local da variância intra-cluster, sem garantir o ótimo global. **Logo, B.**

---

## onia-q043 · Questão 71 · Eixo 5 · mc · 10 pts

Um modelo de classificação apresenta acurácia de 95% no conjunto de teste, mas o dataset está extremamente desbalanceado: 95% dos exemplos pertencem à classe majoritária. Qual métrica é MAIS apropriada para avaliar o desempenho real do modelo?

**Alternativas**

- **A)** Acurácia (accuracy)
- **B)** Precisão (precision)
- **C)** Revocação (recall)
- **D)** F1-Score
- **E)** Especificidade (true negative rate), pois mede o acerto na classe majoritária.

**Resposta:** D

### Resolução

Com classes desbalanceadas (95% × 5%), a acurácia é dominada pela classe majoritária: prever sempre a majoritária já dá 95%. O F1-Score combina precisão e recall pela média harmônica e pune o modelo que acerta a maioria mas erra a minoria.

A acurácia (A) é enganosa; precisão (B) e recall (C), isolados, escondem o outro lado; a especificidade (E) também é dominada pela maioria. **Logo, D.**

---

## onia-q044 · Questão 49 · Eixo 6 · mc · 10 pts

Um pesquisador está construindo um sistema de classificação de imagens médicas. Ele treina uma CNN e observa que a rede converge rapidamente no conjunto de treinamento, mas o desempenho no conjunto de validação oscila significativamente entre épocas. Qual das seguintes técnicas é MAIS adequada para estabilizar o treinamento e melhorar a generalização?

**Alternativas**

- **A)** Aumentar o número de filtros em cada camada convolucional para aumentar a capacidade do modelo.
- **B)** Aplicar data augmentation nos dados de treinamento e utilizar batch normalization para estabilizar as distribuições internas das ativações.
- **C)** Remover todas as camadas de pooling para preservar a resolução espacial completa das imagens.
- **D)** Usar uma taxa de aprendizado constante e muito alta para escapar de mínimos locais.
- **E)** Aumentar a profundidade da rede adicionando mais camadas densas com ativação sigmoid.

**Resposta:** B

### Resolução

A alternativa B está correta porque combina data augmentation (que aumenta a variedade dos dados de treinamento) com batch normalization (que estabiliza as distribuições internas das ativações, reduzindo a oscilação entre épocas). A alternativa A está incorreta porque aumentar a capacidade do modelo pode piorar o overfitting. A alternativa C está incorreta porque pooling é importante para reduzir dimensionalidade. A alternativa D está incorreta porque learning rate alto causa oscilação. A alternativa E está incorreta porque sigmoid nas camadas intermediárias causa vanishing gradient e mais profundidade piora o problema.
**Logo, B.**

---

## onia-q045 · Questão 87 · Eixo 6 · mc · 10 pts

Em uma Rede Neural Convolucional (CNN), o que significa "weight sharing" (compartilhamento de pesos)?

**Alternativas**

- **A)** Todos os neurônios da rede compartilham os mesmos pesos, tornando o modelo uma rede rasa.
- **B)** Um mesmo filtro (kernel) com os mesmos pesos é aplicado a diferentes regiões da entrada, reduzindo o número de parâmetros e permitindo detecção de padrões translation-invariant.
- **C)** Os pesos da camada de saída são copiados para a camada de entrada.
- **D)** Cada neurônio em uma camada convolucional tem pesos diferentes, mas todos são inicializados com o mesmo valor.
- **E)** Os pesos são compartilhados apenas entre a camada convolucional e a camada densa final, o que dispensa a operação de flatten.

**Resposta:** B

### Resolução

Weight sharing (compartilhamento de pesos) significa que o mesmo filtro (conjunto de pesos) é aplicado a todas as posições da imagem de entrada. Em vez de pesos diferentes para cada posição, o mesmo conjunto é reutilizado.

**Por que reduz os parâmetros:** uma camada fully connected com entrada de N pixels e M neurônios precisa de N×M pesos; um filtro F×F da CNN precisa de F×F pesos (mais 1 viés), independentemente do tamanho da imagem. Para uma imagem 100×100, uma camada densa precisaria de 10.000×M pesos, enquanto um filtro 3×3 precisa de 9.

**Por que detecta o mesmo padrão em qualquer posição:** um padrão relevante (por exemplo, uma borda vertical) é relevante em qualquer canto da imagem; o mesmo filtro o detecta onde ele estiver, o que dá invariância a translação.

A está incorreta: não é um compartilhamento global que torna a rede rasa. C está incorreta: não há cópia de pesos da saída para a entrada. D está incorreta: os pesos são compartilhados espacialmente, não apenas inicializados iguais. E está incorreta: o compartilhamento acontece dentro da convolução e o flatten continua sendo usado. **Logo, B.**

---

## onia-q046 · Questão 09 · Eixo 5 · mc · 10 pts

Um cientista de dados está treinando um classificador para identificar e-mails de spam. Após o treinamento, ele observa que o modelo tem precisão de 99% e recall de 60%. Ao analisar o problema, ele percebe que muitos e-mails legítimos estão sendo classificados como spam (falsos positivos). Qual seria a ação MAIS adequada para melhorar o desempenho do modelo considerando o impacto no negócio?

**Alternativas**

- **A)** Aumentar o limiar de classificação (threshold) para reduzir falsos positivos, mesmo que isso reduza o recall.
- **B)** Aumentar o limiar de classificação para aumentar o recall, aceitando mais falsos positivos.
- **C)** Adicionar mais features ao modelo, como o comprimento do e-mail e o número de links.
- **D)** Trocar o algoritmo de classificação de Naive Bayes para uma SVM com kernel linear.
- **E)** Remover todos os e-mails de spam do conjunto de treinamento para evitar falsos positivos.

**Resposta:** A

### Resolução

A alternativa A está correta porque aumentar o limiar de classificação reduz falsos positivos (e-mails legítimos sinalizados como spam), que é o problema identificado — muitos e-mails legítimos estão sendo classificados como spam. Embora isso reduza o recall, é a ação mais adequada para o impacto no negócio descrito. A alternativa B está incorreta porque aumentar o limiar diminui, não aumenta, o recall. A alternativa C pode ajudar, mas não resolve diretamente o problema de falsos positivos. A alternativa D pode melhorar o modelo, mas não é a ação mais direta. A alternativa E removeria dados de treinamento, piorando o modelo.
**Logo, A.**

---

## onia-q047 · Questão 39 · Eixo 6 · mc · 10 pts

Um pesquisador está comparando diferentes arquiteturas de redes neurais recorrentes para uma tarefa de tradução automática. Ele observa que a LSTM consegue manter dependências de longo prazo em frases longas, enquanto uma RNN simples "esquece" informações do início da frase. Qual componente da LSTM é responsável por controlar o que deve ser esquecido e o que deve ser mantido na memória de longo prazo?

**Alternativas**

- **A)** O gate de saída (output gate), que controla quais informações são passadas para a próxima camada.
- **B)** O gate de esquecimento (forget gate), que decide quais informações da célula de memória anterior devem ser descartadas, e o gate de entrada (input gate), que decide quais novas informações são armazenadas.
- **C)** A camada de embedding, que converte palavras em vetores densos de alta dimensão.
- **D)** O mecanismo de attention, que permite ao modelo focar em diferentes partes da sequência de entrada.
- **E)** A operação de concatenação, que combina o hidden state anterior com a entrada atual.

**Resposta:** B

### Resolução

A alternativa B está correta porque o gate de esquecimento (forget gate) decide quais informações da célula de memória anterior devem ser descartadas, e o gate de entrada (input gate) decide quais novas informações são armazenadas na memória. Esses dois gates juntos controlam o que deve ser lembrado e esquecido, resolvendo o problema de dependências de longo prazo. A alternativa A descreve o output gate, que controla a saída, não o armazenamento. A alternativa C descreve embeddings. A alternativa D descreve attention, que é um mecanismo do Transformer. A alternativa E descreve uma operação auxiliar, não o controle de memória.
**Logo, B.**

---

## onia-q048 · Questão 12 · Eixo 5 · mc · 10 pts

Um hospital desenvolveu um modelo para detectar uma doença rara que afeta 1% da população. O modelo foi avaliado e apresentou as seguintes métricas: acurácia de 99%, precisão de 85% e recall de 70%. O diretor do hospital afirma que o modelo é excelente porque a acurácia é de 99%. Qual é o problema com essa avaliação e qual métrica deveria ser priorizada?

**Alternativas**

- **A)** A acurácia é enganosa porque o dataset é balanceado; a métrica ideal seria o F1-Score.
- **B)** A acurácia é enganosa por causa do desbalanceamento de classes — um modelo que sempre prediz "não doente" já teria 99% de acurácia. Deveria-se priorizar o recall, pois perder um caso positivo tem consequências graves.
- **C)** A precisão é a métrica mais importante porque ela indica a confiabilidade das predições positivas.
- **D)** O problema é que a acurácia foi calculada incorretamente; o valor correto seria 50%.
- **E)** As métricas estão corretas; o problema é apenas que o dataset é pequeno demais para ser confiável.

**Resposta:** B

### Resolução

A alternativa B está correta porque, com 99% de exemplos negativos, um modelo que sempre prediz "não doente" já teria 99% de acurácia. A acurácia é enganosa nesse cenário de desbalanceamento extremo. O recall de 70% significa que 30% dos casos positivos (doentes) estão sendo perdidos, o que é grave em diagnóstico médico. Deveria-se priorizar o recall para minimizar falsos negativos. A alternativa A está incorreta porque o dataset não é balanceado. A alternativa C está incorreta porque precisão não é a prioridade — o foco é não perder casos positivos. As alternativas D e E são incorretas.
**Logo, B.**

---

## onia-q049 · Questão 54 · Eixo 6 · mc · 10 pts

Em um problema de classificação multiclasse com 10 classes, qual função de ativação é mais adequada para a camada de saída e por quê?

**Alternativas**

- **A)** Sigmoid, pois normaliza as saídas entre 0 e 1 para cada classe.
- **B)** ReLU, pois gera valores positivos que representam a probabilidade de cada classe.
- **C)** Softmax, pois converte os logits em uma distribuição de probabilidade onde todas as saídas somam 1.
- **D)** Tanh, pois produz valores entre -1 e 1 que podem ser interpretados como scores.
- **E)** Leaky ReLU, pois evita neurônios mortos e produz, para cada classe, uma probabilidade normalizada.

**Resposta:** C

### Resolução

A alternativa C está correta porque a Softmax converte os logits (saídas brutas da rede) em uma distribuição de probabilidade onde todas as saídas somam 1, representando a probabilidade de cada classe. Isso é ideal para classificação multiclasse. A alternativa A (sigmoid) produz probabilidades independentes que não somam 1, inadequado para multiclasse. A alternativa B (ReLU) não produz probabilidades — gera valores positivos ilimitados. A alternativa D (tanh) produz valores entre -1 e 1, não interpretáveis como probabilidades. A alternativa E (Leaky ReLU) é uma função de ativação para camadas ocultas, não para saída.
**Logo, C.**

---

## onia-q050 · Questão 82 · Eixo 6 · mc · 10 pts

Pesquisadores de NLP estão traduzindo textos do português para o inglês e precisam decidir entre usar uma RNN (LSTM) bidirecional e um Transformer encoder-decoder.

**a)** Explique como uma RNN LSTM processa uma sequência de palavras e qual é sua limitação fundamental em relação a dependências de longo prazo. (3 pts)

**b)** Explique como o mecanismo de autoatenção (self-attention) do Transformer resolve essa limitação, permitindo acesso direto a qualquer posição da sequência. (3 pts)

**c)** Além do self-attention, cite e explique mais duas vantagens do Transformer sobre RNNs para tarefas de tradução. (4 pts)

**Alternativas**

- **A)** (a) A LSTM processa todos os tokens em paralelo; (b) o self-attention acessa posições diretamente com custo O(N); (c) as vantagens são apenas a não-linearidade e o uso de embeddings.
- **B)** (a) A LSTM processa token a token, mantendo estado oculto e gates, mas a informação precisa percorrer todos os passos intermediários para conectar posições distantes; (b) o self-attention conecta qualquer par de posições diretamente, em paralelo; (c) paralelização e melhor captura de dependências longas, sem degradação pelo caminho sequencial.
- **C)** (a) A LSTM não possui estado oculto; (b) o self-attention só olha posições vizinhas; (c) as vantagens são o menor custo de memória O(N) e a dispensa de positional encoding.
- **D)** (a) A LSTM bidirecional não tem limitação de longo prazo; (b) o self-attention resolve a limitação calculando uma média fixa da sequência; (c) as vantagens são a invariância a permutação e o menor número de parâmetros.
- **E)** (a) A LSTM processa a frase inteira de uma vez; (b) o self-attention depende dos passos intermediários da RNN; (c) as vantagens são apenas a velocidade de treino e o custo O(1).

**Resposta:** B

### Resolução

**a)** RNN LSTM e limitação com dependências de longo prazo:

**Como a LSTM processa uma sequência:**
Uma LSTM (Long Short-Term Memory) processa a sequência de palavras **uma palavra por vez**, da esquerda para a direita. Em cada passo, ela recebe a palavra atual e o estado oculto (hidden state) da etapa anterior. A LSTM possui **portões** (gates) — de esquecimento, de entrada e de saída — que controlam quais informações são lembradas, quais são esquecidas e quais são passadas adiante.

**Limitação fundamental:**
Embora a LSTM seja projetada para lidar melhor com dependências de longo prazo que a RNN tradicional, ela ainda precisa processar as palavras **sequencialmente**. Para conectar uma palavra no início da frase com uma palavra no final, a informação precisa passar por todos os passos intermediários. Mesmo com os portões, a informação pode se degradar ou se perder ao longo de muitos passos, especialmente em frases muito longas.

**b)** Como o self-attention resolve essa limitação:

O mecanismo de **self-attention** do Transformer permite que cada palavra da sequência acesse diretamente qualquer outra palavra, sem precisar passar por todos os passos intermediários.

Para cada palavra, o self-attention calcula um "ponto de atenção" com **todas** as outras palavras da sequência simultaneamente. Isso cria uma "conexão direta" entre qualquer par de palavras, independentemente de onde elas estão na sequência.

**Exemplo:** Na frase "O gato que estava sentado no chão comeu o peixe", o self-attention permite que "comeu" preste atenção diretamente em "gato", mesmo que estejam separados por várias palavras intermediárias. Na LSTM, essa informação teria que percorrer toda a frase passo a passo.

**c)** Duas vantagens do Transformer sobre RNNs para tradução:

**1. Paralelização:**
O Transformer processa todas as palavras de uma sequência **simultaneamente** (em paralelo), enquanto a RNN precisa processar sequencialmente (uma palavra por vez). Isso permite treinar Transformers muito mais rápido em GPUs modernas, aproveitando o processamento paralelo. Para tradução de textos longos, essa diferença de velocidade é enorme.

**2. Captura de relações de longo prazo mais eficiente:**
Como cada palavra pode "ver" todas as outras diretamente (via self-attention), o Transformer não sofre com a degradação de informação ao longo de sequências longas. As relações entre palavras distantes são capturadas com a mesma facilidade que palavras próximas, sem o problema de vanishing/exploding gradient em sequências longas.
**Comparando as alternativas:** A erra ao dizer que a LSTM é paralela e ao afirmar custo O(N). C erra ao negar o estado oculto e ao restringir o attention a vizinhos. D erra ao negar a limitação de longo prazo e ao reduzir o attention a uma média fixa. E erra ao inverter a ordem de processamento e as vantagens. **Logo, B.**

---

## onia-q051 · Questão 77 · Eixo 5 · mc · 10 pts

Um engenheiro de dados está comparando dois métodos de ensemble para prever atrasos em voos usando um dataset tabular com 50 features numéricas e categóricas.

**a)** Explique como o **Random Forest** constrói suas árvores de decisão e por que a aleatoriedade na seleção de features ajuda a reduzir overfitting. (3 pts)

**b)** Explique como o **Gradient Boosting** constrói suas árvores e como cada nova árvore se relaciona com os erros das árvores anteriores. (3 pts)

**c)** Compare os dois métodos em termos de: (i) velocidade de treinamento, (ii) interpretabilidade, (iii) tendência a overfitting quando há poucos dados. (4 pts)

**Alternativas**

- **A)** (a) O Random Forest treina árvores independentes com bootstrap e subconjunto aleatório de features, e a diversidade resultante reduz a variância; (b) o Gradient Boosting treina árvores sequencialmente nos resíduos, reduzindo o viés; (c) o Random Forest treina mais rápido (paralelizável) e overfita menos com poucos dados, enquanto o Gradient Boosting é mais lento e mais propenso a overfitting; quanto à interpretabilidade, o boosting permite decompor a contribuição de cada árvore, enquanto o Random Forest é uma votação de muitas árvores.
- **B)** (a) O Random Forest treina árvores sequenciais nos resíduos; (b) o Gradient Boosting treina árvores independentes com bootstrap; (c) o Gradient Boosting é mais rápido e menos propenso a overfitting.
- **C)** (a) O Random Forest é uma única árvore; (b) o Gradient Boosting é a média de árvores independentes; (c) ambos têm a mesma velocidade e a mesma interpretabilidade.
- **D)** (a) O Random Forest não usa aleatoriedade na escolha de features; (b) cada árvore do Gradient Boosting é treinada nos dados originais, não nos erros; (c) o Random Forest é mais interpretável que o Gradient Boosting.
- **E)** (a) O Random Forest amostra sem reposição; (b) o Gradient Boosting usa votação das árvores; (c) a interpretabilidade é igual e o Gradient Boosting nunca sofre overfitting.

**Resposta:** A

### Resolução

**a)** Random Forest:

**Como constrói as árvores:**
O Random Forest constrói múltiplas árvores de decisão, onde cada árvore é treinada com:
1. **Bootstrap (amostragem com reposição):** Cada árvore recebe um subconjunto aleatório dos dados de treinamento (com reposição), então algumas amostras aparecem repetidas e outras ficam de fora.
2. **Seleção aleatória de features:** Em cada nó da árvore, apenas um subconjunto aleatório das features é considerado para a melhor divisão.

**Por que a aleatoriedade reduz overfitting:**
Cada árvore vê uma versão ligeiramente diferente dos dados e usa features diferentes. Isso faz com que as árvores sejam **diversas** — cada uma capturando padrões diferentes. Quando combinamos as previsões de todas (votação), os erros individuais se cancelam, resultando em um modelo mais robusto e com menor tendência a memorizar os dados de treino.

**b)** Gradient Boosting:

**Como constrói as árvores:**
O Gradient Boosting constrói árvores **sequencialmente** (uma de cada vez). Cada nova árvore é treinada para **corrigir os erros** das árvores anteriores. Especificamente:
1. A primeira árvore é treinada normalmente.
2. A segunda árvore é treinada nos **resíduos** (erros) da primeira — ou seja, ela tenta prever o que a primeira errou.
3. A terceira corrige os erros da combinação das duas anteriores, e assim por diante.

**Relação com erros anteriores:**
Cada nova árvore se concentra nas amostras que foram classificadas incorretamente pelas árvores anteriores. A previsão final é a **soma** das previsões de todas as árvores (ponderada por uma taxa de aprendizado). Diferente do Random Forest, onde as árvores são independentes, no Gradient Boosting cada árvore depende das anteriores.

**c)** Comparação:

| Critério | Random Forest | Gradient Boosting |
|---|---|---|
| **(i) Velocidade de treinamento** | Mais rápido — as árvores são independentes e podem ser treinadas em paralelo | Mais lento — as árvores são sequenciais, cada uma depende da anterior |
| **(ii) Interpretabilidade** | Menos interpretável — muitas árvores votando, difícil entender a decisão final | Ligeiramente mais interpretável — pode-se analisar a contribuição de cada árvore na soma |
| **(iii) Tendência a overfitting com poucos dados** | Menor tendência — a aleatoriedade e votação ajudam a regularizar | Maior tendência — como corrige erros sequencialmente, pode acabar memorizando ruído quando há poucos dados |
**Comparando as alternativas:** B inverte os papéis (o Random Forest é o paralelo e independente; o boosting é o sequencial nos resíduos) e erra a comparação de velocidade e overfitting. C descreve os métodos de forma errada. D nega a aleatoriedade do Random Forest e descreve mal o boosting. E erra o tipo de amostragem, o mecanismo de combinação e nega o overfitting do boosting. **Logo, A.**

---

## onia-q052 · Questão 91 · Eixo 5 · mc · 10 pts

Em um curso de RL, o professor compara Q-Learning e SARSA usando o exemplo de um agente que navega em um grid world com uma zona de perigo (recompensa negativa alta) perto do caminho mais curto até o objetivo.

**a)** Explique a diferença fundamental entre Q-Learning (off-policy) e SARSA (on-policy) em termos de como cada algoritmo seleciona as ações durante o treinamento. (3 pts)

**b)** Neste cenário com zona de perigo, qual algoritmo (Q-Learning ou SARSA) tende a aprender um caminho mais seguro, mais longo? Justifique. (3 pts)

**c)** Qual dos dois algoritmos tende a encontrar o caminho mais curto (mesmo que arriscado)? Justifique, explicando o conceito de política alvo (target policy) vs política de comportamento (behavior policy). (4 pts)

**Alternativas**

- **A)** (a) Q-Learning é on-policy e SARSA é off-policy; (b) SARSA aprende o caminho mais curto; (c) Q-Learning aprende o caminho mais seguro porque usa behavior policy greedy.
- **B)** (a) Q-Learning é off-policy (target greedy, behavior ε-greedy) e SARSA é on-policy (a mesma política age e aprende); (b) SARSA tende a aprender o caminho mais seguro (e longo), pois sua target policy inclui a exploração ε-greedy; (c) Q-Learning tende ao caminho mais curto (mesmo arriscado), pois assume ação greedy no futuro.
- **C)** (a) Ambos são on-policy; (b) Q-Learning aprende o caminho seguro; (c) SARSA aprende o curto porque explora menos.
- **D)** (a) A diferença é só a taxa de aprendizado; (b) ambos convergem para o mesmo caminho; (c) target e behavior policy são sempre iguais.
- **E)** (a) SARSA usa max sobre ações e Q-Learning usa a ação real; (b) Q-Learning aprende o caminho seguro; (c) não há relação entre política alvo e comportamento.

**Resposta:** B

### Resolução

**a)** Q-Learning (off-policy): a target policy é greedy, ou seja, a atualização usa max_a Q(s′, a) mesmo que o agente tenha agido de forma exploratória; a behavior policy é ε-greedy. SARSA (on-policy): a atualização usa o Q da ação que a política atual realmente escolheu no próximo passo, incluindo a exploração; target e behavior policy são a mesma.

**b)** SARSA tende ao caminho mais seguro (e mais longo): perto da zona de perigo há chance de a exploração escolher uma ação que entre nela, e o SARSA aprende esse risco porque o experiencia no treino. O Q-Learning assume que no futuro será escolhida a melhor ação e pode aprender o caminho curto que passa perto do perigo.

**c)** Target policy é a política usada para calcular o alvo da atualização; behavior policy é a política usada para agir. No Q-Learning elas diferem (off-policy, target greedy); no SARSA coincidem (on-policy, ε-greedy). Isso explica por que o Q-Learning aprende o caminho mais curto mesmo arriscado e o SARSA o mais seguro.

**Logo, B.**

---

## onia-q053 · Questão 44 · Eixo 6 · mc · 10 pts

A função de ativação ReLU (Rectified Linear Unit) é definida como f(x) = max(0, x). Qual é a principal vantagem da ReLU em comparação com a sigmoid em redes neurais profundas?

**Alternativas**

- **A)** A ReLU produz sempre valores entre 0 e 1, facilitando a interpretação das saídas.
- **B)** A ReLU mitiga o problema do gradiente desaparecendo, pois seu gradiente é constante (1) para valores positivos, ao contrário da saturação da sigmoid.
- **C)** A ReLU garante que o gradiente nunca seja zero, permitindo aprendizado em todos os neurônios.
- **D)** A ReLU introduz não-linearidade suave, diferente da sigmoid que é descontínua.
- **E)** A ReLU é mais interpretável que a sigmoid, pois seus valores de saída são sempre positivos e facilitam a visualização dos padrões aprendidos.

**Resposta:** B

### Resolução

A alternativa B está correta porque a ReLU mitiga o gradiente desaparecendo: para valores positivos, seu gradiente é constante e igual a 1, ao contrário da sigmoid cujo gradiente se aproxima de zero para valores extremos (saturação). Isso permite que gradientes fluam melhor durante a retropropagação. A alternativa A está incorreta porque ReLU produz valores ≥ 0, não entre 0 e 1. A alternativa C está incorreta porque ReLU pode ter gradiente zero para valores negativos (problema de "dying ReLU"). A alternativa D está incorreta porque a sigmoid é contínua, não descontínua. A alternativa E está incorreta porque interpretabilidade não é a principal vantagem da ReLU.
**Logo, B.**

---

## onia-q054 · Questão 67 · Eixo 6 · mc · 10 pts

Considere um perceptron com os seguintes pesos e viés:

w₁ = 0.5, w₂ = −0.5, b = 0.1

Função de ativação: degrau unitário (1 se z ≥ 0, 0 caso contrário).

**a)** Compute a saída do perceptron para cada uma das 4 entradas da tabela-verdade do XOR. (4 pts)

**b)** Compare as saídas obtidas com a tabela-verdade esperada do XOR. O perceptron funciona corretamente? (3 pts)

**c)** A porta XOR é linearmente separável? Justifique geometricamente (pense em um plano separando as classes no espaço 2D). (3 pts)

| Entrada | Saída Esperada (XOR) |
|---------|---------------------|
| (0, 0) | 0 |
| (0, 1) | 1 |
| (1, 0) | 1 |
| (1, 1) | 0 |

**Fórmula:** z = w₁·x₁ + w₂·x₂ + b

**Alternativas**

- **A)** (a) Saídas 1, 0, 1, 1 para (0,0), (0,1), (1,0), (1,1); (b) acerta todas as 4 entradas; (c) o XOR é linearmente separável.
- **B)** (a) Saídas 1, 0, 1, 1; (b) acerta apenas (1,0), ou seja, 1 de 4; (c) o XOR não é linearmente separável, pois nenhuma reta separa (0,0) e (1,1) de (0,1) e (1,0).
- **C)** (a) Saídas 0, 1, 1, 0; (b) acerta todas; (c) é linearmente separável.
- **D)** (a) Saídas 1, 0, 0, 1; (b) acerta 2 de 4; (c) é separável por uma reta de inclinação negativa.
- **E)** (a) Saídas 1, 0, 1, 1; (b) acerta 3 de 4; (c) não é separável apenas por causa do viés b = 0,1, que poderia ser ajustado para torná-lo separável.

**Resposta:** B

### Resolução

**a)** Saída do perceptron para cada entrada do XOR:

**Fórmula:** z = w₁·x₁ + w₂·x₂ + b = 0,5·x₁ + (−0,5)·x₂ + 0,1

**Entrada (0, 0):**
z = 0,5 × 0 + (−0,5) × 0 + 0,1 = 0 + 0 + 0,1 = 0,1
Como z = 0,1 ≥ 0 → **saída = 1**

**Entrada (0, 1):**
z = 0,5 × 0 + (−0,5) × 1 + 0,1 = 0 − 0,5 + 0,1 = −0,4
Como z = −0,4 < 0 → **saída = 0**

**Entrada (1, 0):**
z = 0,5 × 1 + (−0,5) × 0 + 0,1 = 0,5 + 0 + 0,1 = 0,6
Como z = 0,6 ≥ 0 → **saída = 1**

**Entrada (1, 1):**
z = 0,5 × 1 + (−0,5) × 1 + 0,1 = 0,5 − 0,5 + 0,1 = 0,1
Como z = 0,1 ≥ 0 → **saída = 1**

**b)** Comparação com tabela-verdade do XOR:

| Entrada | Saída obtida | Saída esperada (XOR) | Correto? |
|---------|-------------|----------------------|----------|
| (0, 0) | 1 | 0 | ❌ |
| (0, 1) | 0 | 1 | ❌ |
| (1, 0) | 1 | 1 | ✅ |
| (1, 1) | 1 | 0 | ❌ |

O perceptron **não funciona corretamente** — ele acerta apenas 1 das 4 entradas (25% de acurácia).

**c)** A porta XOR é linearmente separável?

**Não.** A porta XOR **não é linearmente separável.**

Geometricamente, no plano 2D, as quatro entradas formam:
- (0,0) e (1,1) → classe 0 (saída 0)
- (0,1) e (1,0) → classe 1 (saída 1)

Não é possível traçar **uma única linha reta** que separe os pontos da classe 0 dos pontos da classe 1. Qualquer reta que separe (0,0) de (0,1) não consegue ao mesmo tempo separar (1,1) de (1,0). Isso é facilmente verificável visualizando os pontos em um gráfico 2D — as duas classes estão "entrelaçadas" em forma de X.

Um perceptron (com apenas uma camada) só pode resolver problemas linearmente separáveis, por isso falha no XOR. Para resolver o XOR, seria necessário usar um perceptron multicamada (MLP).
**Comparando as alternativas:** A e C erram as saídas (C diz o oposto do XOR); D erra as saídas e a contagem; E erra a contagem e atribui a falha ao viés, quando o XOR não é separável por nenhuma reta. **Logo, B.**

---

## onia-q055 · Questão 75 · Eixo 5 · mc · 10 pts

t-SNE é uma técnica de redução de dimensionalidade frequentemente usada para visualização de dados de alta dimensão. Qual é a característica principal do t-SNE em relação à preservação de estrutura?

**Alternativas**

- **A)** t-SNE preserva perfeitamente as distâncias globais entre todos os pontos.
- **B)** t-SNE preserva principalmente a estrutura local (vizinhos próximos permanecem próximos), podendo distorcer distâncias globais.
- **C)** t-SNE é uma técnica linear que encontra o melhor hiperplano de separação.
- **D)** t-SNE preserva apenas a variância total dos dados, sem considerar vizinhança.
- **E)** t-SNE é supervisionado: maximiza a separação entre classes rotuladas e por isso preserva as distâncias globais.

**Resposta:** B

### Resolução

A alternativa B está correta porque o t-SNE é uma técnica não-linear de redução de dimensionalidade que preserva principalmente a estrutura local — pontos que estão próximos no espaço de alta dimensão permanecem próximos na representação 2D/3D. No entanto, ele pode distorcer distâncias globais entre clusters distantes. A alternativa A está incorreta porque t-SNE não preserva distâncias globais perfeitamente. A alternativa C está incorreta porque t-SNE é não-linear. A alternativa D está incorreta porque t-SNE considera vizinhança — é isso que o torna útil para visualização.
A alternativa E está incorreta porque o t-SNE é não supervisionado e não preserva distâncias globais. **Logo, B.**

---

## onia-q056 · Questão 08 · Eixo 5 · mc · 10 pts

Considere uma empresa que deseja prever a demanda de seus produtos ao longo do tempo usando dados históricos de vendas. A série temporal apresenta padrões sazonais (vendas maiores em dezembro) e tendências de longo prazo. Qual das abordagens de modelagem seria MAIS adequada para capturar automaticamente tanto a sazonalidade quanto a tendência?

**Alternativas**

- **A)** Regressão linear simples, pois a tendência é linear.
- **B)** K-Nearest Neighbors (K-NN), pois ele encontra padrões semelhantes no histórico.
- **C)** LSTM (Long Short-Term Memory), pois é capaz de capturar dependências de longo prazo e padrões temporais complexos.
- **D)** Árvore de decisão única, pois ela pode partitionar os dados por período do ano.
- **E)** Naive Bayes, pois ele assume independência entre os passos de tempo.

**Resposta:** C

### Resolução

A alternativa C está correta porque a LSTM (Long Short-Term Memory) é uma rede neural recorrente capaz de capturar dependências de longo prazo e padrões temporais complexos, incluindo sazonalidade e tendências de longo prazo. Ela possui gates que controlam o fluxo de informação, permitindo memorizar padrões ao longo de muitos passos de tempo. A alternativa A (regressão linear simples) não captura sazonalidade. A alternativa B (K-NN) não é adequada para séries temporais sem adaptação. A alternativa D (árvore de decisão única) tem capacidade limitada para padrões temporais. A alternativa E (Naive Bayes) assume independência, o oposto do que se precisa.
**Logo, C.**

---

## onia-q057 · Questão 83 · Eixo 3 · mc · 10 pts

Considere o seguinte dataset bruto de uma loja virtual:

| data_da_compra | preço | quantidade | categoria | UF  |
|----------------|-------|------------|-----------|-----|
| 2025-03-01     | 50    | 2          | Eletrônico| SP  |
| 2025-03-01     | 30    | 1          | Roupas    | RJ  |
| 2025-03-02     | 80    | 4          | Eletrônico| MG  |
| 2025-03-03     | 20    | 3          | Roupas    | SP  |
| 2025-03-03     | 50    | 1          | Livros    | RJ  |

**a)** Proponha e compute 4 features derivadas (colunas novas) a partir dos dados existentes. Apresente os valores para cada linha. (4 pts)

**b)** Aplique one-hot encoding na coluna **categoria**. Apresente a tabela resultante. (3 pts)

**c)** Aplique normalização min-max na coluna **preço**:
$$\text{Norm}(x) = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

Apresente os valores normalizados. (3 pts)

**Alternativas**

- **A)** (a) total_gasto = 100, 30, 320, 60, 50 e preço_unitário = 25, 30, 20, 6,67, 50; (b) cat_Eletrônico = 1, 0, 1, 0, 0; (c) min-max do preço = 0,50; 0,17; 1,00; 0,00; 0,50.
- **B)** (a) total_gasto = 50, 30, 80, 20, 50 (o próprio preço); (b) cat_Eletrônico = 1, 1, 1, 1, 1; (c) min-max = 0,30; 0,10; 0,60; 0,00; 0,30.
- **C)** (a) total_gasto = 100, 30, 320, 60, 50; (b) o one-hot substitui categoria por rótulos 0, 1, 2; (c) min-max = 0,625; 0,375; 1,00; 0,25; 0,625.
- **D)** (a) total_gasto = 100, 30, 320, 60, 50; (b) cat_Eletrônico = 1, 0, 1, 0, 0; (c) min-max = 0,50; 0,17; 1,00; 0,17; 0,50.
- **E)** (a) total_gasto = 52, 31, 84, 23, 51; (b) cat_Eletrônico = 1, 0, 1, 0, 0; (c) min-max = 0,50; 0,17; 1,00; 0,00; 1,00.

**Resposta:** A

### Resolução

**a)** 4 features derivadas:

| data_da_compra | preço | quantidade | categoria | UF | **total_gasto** | **preço_unitário** | **dia_semana** | **é_SP** |
|----------------|-------|------------|-----------|-----|----------------|--------------------|--------------|----|
| 2025-03-01 | 50 | 2 | Eletrônico | SP | 50×2 = **100** | 50/2 = **25** | Sábado | **1** |
| 2025-03-01 | 30 | 1 | Roupas | RJ | 30×1 = **30** | 30/1 = **30** | Sábado | **0** |
| 2025-03-02 | 80 | 4 | Eletrônico | MG | 80×4 = **320** | 80/4 = **20** | Domingo | **0** |
| 2025-03-03 | 20 | 3 | Roupas | SP | 20×3 = **60** | 20/3 ≈ **6,67** | Segunda | **1** |
| 2025-03-03 | 50 | 1 | Livros | RJ | 50×1 = **50** | 50/1 = **50** | Segunda | **0** |

**Features criadas:**
1. **total_gasto** = preço × quantidade (valor total da compra)
2. **preço_unitário** = preço / quantidade (preço por unidade)
3. **dia_semana** = dia da semana extraído da data (0=Domingo, 1=Segunda, ...)
4. **é_SP** = 1 se UF=SP, 0 caso contrário (indicador binário do estado)

**b)** One-hot encoding na coluna categoria:

| data_da_compra | preço | quantidade | UF | **cat_Eletrônico** | **cat_Livros** | **cat_Roupas** |
|----------------|-------|------------|-----|--------------------|----------------|----------------|
| 2025-03-01 | 50 | 2 | SP | **1** | **0** | **0** |
| 2025-03-01 | 30 | 1 | RJ | **0** | **0** | **1** |
| 2025-03-02 | 80 | 4 | MG | **1** | **0** | **0** |
| 2025-03-03 | 20 | 3 | SP | **0** | **0** | **1** |
| 2025-03-03 | 50 | 1 | RJ | **0** | **1** | **0** |

Cada categoria vira uma coluna binária (0 ou 1). Apenas uma das colunas de categoria vale 1 por linha.

**c)** Normalização min-max na coluna preço:

**Valores:** 50, 30, 80, 20, 50
- x_min = 20
- x_max = 80
- Denominador: x_max − x_min = 80 − 20 = 60

**Cálculos:**
- 50: (50 − 20) / 60 = 30/60 = **0,50**
- 30: (30 − 20) / 60 = 10/60 = **0,17** (aproximadamente)
- 80: (80 − 20) / 60 = 60/60 = **1,00**
- 20: (20 − 20) / 60 = 0/60 = **0,00**
- 50: (50 − 20) / 60 = 30/60 = **0,50**

**Valores normalizados:** 0,50 | 0,17 | 1,00 | 0,00 | 0,50
**Comparando as alternativas:** B erra total_gasto e one-hot; C erra o one-hot (ordinal) e o min-max (sem x_min); D erra a linha 4; E erra total_gasto e a linha 5. **Logo, A.**

---

## onia-q058 · Questão 69 · Eixo 6 · mc · 10 pts

Um Transformer é utilizado para processar documentos longos.

**a)** O que é "context window" (janela de contexto) em um Transformer? (2 pts)

**b)** Qual é a complexidade computacional do mecanismo de autoatenção em relação ao comprimento da sequência N? Justifique. (3 pts)

**c)** Nomeie e explique brevemente duas técnicas utilizadas para lidar com documentos que excedem a context window de um Transformer. (4 pts)

**d)** Qual é a limitação prática do positional encoding padrão de seno/cosseno quando a sequência de teste é mais longa que a de treino? (1 pt)

**Alternativas**

- **A)** (a) Context window é o número máximo de tokens processados de uma vez; (b) o self-attention é O(N); (c) janela deslizante e atenção hierárquica; (d) o positional encoding senoidal extrapola perfeitamente para qualquer comprimento.
- **B)** (a) Context window é o número máximo de tokens processados de uma vez; (b) o self-attention é O(N²), pois cada um dos N tokens se compara com os N tokens, formando uma matriz N×N; (c) janela deslizante e atenção hierárquica; (d) o positional encoding senoidal não extrapola bem além do comprimento visto no treino, pois as posições novas são representações não aprendidas.
- **C)** (a) Context window é o número máximo de camadas; (b) O(N²) por causa das camadas densas; (c) dropout e batch normalization; (d) o positional encoding não tem limitação.
- **D)** (a) Context window é o tamanho do vocabulário; (b) O(N log N); (c) poda de pesos e quantização; (d) o positional encoding limita o batch size.
- **E)** (a) Context window é o número máximo de tokens processados de uma vez; (b) O(N²); (c) janela deslizante e atenção hierárquica; (d) o positional encoding senoidal é um parâmetro treinado, por isso não extrapola.

**Resposta:** B

### Resolução

**a)** Context window é o número máximo de tokens que o Transformer processa de uma vez em uma passagem; é a "memória de curto prazo" do modelo (por exemplo, 4096 tokens).

**b)** O self-attention é O(N²): cada uma das N posições calcula scores contra todas as N posições, formando uma matriz de atenção N×N (N² operações); com 1000 tokens, são 1.000.000 de scores.

**c)** Duas técnicas: **janela deslizante**, que divide o documento em trechos sobrepostos que cabem na janela e combina as representações (ex.: 10.000 tokens em janelas de 4096); e **atenção hierárquica**, que processa blocos, cria representações por bloco e aplica atenção entre elas, formando uma árvore local/global.

**d)** O positional encoding senoidal é fixado para o comprimento visto no treino; posições além disso são extrapolações que o modelo não aprendeu a interpretar, degradando o desempenho.

**Comparando:** A erra a complexidade e a extrapolação; C e D trocam context window, complexidade e técnicas; E erra (d) ao chamar o encoding senoidal de parâmetro treinado. **Logo, B.**

---

## onia-q059 · Questão 92 · Eixo 5 · mc · 10 pts

No aprendizado por reforço, o que representa o **fator de desconto γ (gamma)** na função de valor?

**Alternativas**

- **A)** A probabilidade de transição entre estados
- **B)** A importância relativa das recompensas futuras em relação às imediatas
- **C)** A taxa de aprendizado do agente
- **D)** A taxa de exploração em relação à explotação
- **E)** O número máximo de estados visitados antes de o episódio terminar

**Resposta:** B

### Resolução

O fator de desconto γ pondera recompensas futuras no retorno: G_t = r_{t+1} + γ·r_{t+2} + γ²·r_{t+3} + … . Com γ → 0, o agente valoriza quase só a recompensa imediata (horizonte curto); com γ → 1, recompensas distantes pesam quase tanto quanto as imediatas (horizonte longo). Exemplo: uma recompensa 10 dois passos à frente vale 10·0,1² = 0,1 com γ = 0,1 e 10·0,9² = 8,1 com γ = 0,9.

A está incorreta: a probabilidade de transição é do ambiente. C está incorreta: a taxa de aprendizado é α. D está incorreta: ε regula exploração versus explotação. E está incorreta: o horizonte do episódio não é γ. **Logo, B.**

---

## onia-q060 · Questão 94 · Eixo 6 · mc · 10 pts

Em um Transformer, o mecanismo de atenção (attention) é o componente central que permite ao modelo focar em partes relevantes da sequência de entrada.

**a)** Descreva os três vetores fundamentais do mecanismo de atenção: Query (Q), Key (K) e Value (V). Qual é a intuição por trás de cada um? (3 pts)

**b)** Escreva a fórmula do produto escalar de atenção (scaled dot-product attention) e explique o papel do fator de escala $\frac{1}{\sqrt{d_k}}$. (3 pts)

**c)** O mecanismo de **Multi-Head Attention** usa múltiplas cabeças de atenção. Explique por que múltiplas cabeças são mais eficazes que uma única cabeça e como as saídas das cabeças são combinadas. (4 pts)

**Alternativas**

- **A)** (a) Q é o conteúdo, K é a pergunta e V é o índice; (b) Attention = softmax(QKᵀ)V, sem escala; (c) multi-head concatena as cabeças sem projeção final.
- **B)** (a) Q é o que a posição procura, K é o que cada posição oferece e V é o conteúdo agregado; (b) Attention = softmax(QKᵀ/√d_k)V, e 1/√d_k evita scores grandes que saturam o softmax e zeram o gradiente; (c) múltiplas cabeças capturam relações em subespaços distintos, com projeções próprias, e as saídas são concatenadas e projetadas por W^O.
- **C)** (a) Q, K e V são iguais; (b) a divisão por √d_k aumenta a magnitude dos scores; (c) as cabeças são somadas sem concatenação.
- **D)** (a) Q é o índice, K é o conteúdo e V é a pergunta; (b) Attention = softmax(QK)V/√d_k; (c) multi-head usa uma única projeção compartilhada.
- **E)** (a) Q, K, V são projeções lineares da entrada, mas K e V têm o mesmo papel; (b) o fator de escala é d_k; (c) as cabeças são concatenadas e projetadas, mas não há projeções por cabeça.

**Resposta:** B

### Resolução

**a) Query, Key e Value**

- **Query (Q):** vetor que representa o que a posição atual "procura" nas demais posições; é a consulta feita contra as chaves.
- **Key (K):** vetor que representa "o que cada posição oferece" para ser comparado com a query; o produto Q·K mede a compatibilidade entre a posição atual e cada posição candidata.
- **Value (V):** vetor que carrega o conteúdo efetivamente agregado; depois que o softmax transforma as compatibilidades em pesos, a saída é a média ponderada dos values.

Intuição: Q é a pergunta, K é o rótulo de cada item e V é o conteúdo do item. O mecanismo decide "a quem prestar atenção" comparando Q com K e então "o que trazer" ponderando V.

**b) Fórmula e fator de escala**

$$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

O fator $1/\sqrt{d_k}$ (com $d_k$ a dimensão das chaves) controla a magnitude dos scores de produto escalar. Sem ele, quando $d_k$ é grande os scores têm variância alta e crescem em módulo; o softmax satura (distribuição quase one-hot) e seus gradientes ficam muito pequenos, dificultando o aprendizado. Dividir por $\sqrt{d_k}$ mantém a variância dos scores aproximadamente 1, deixando o softmax numa faixa com gradiente útil.

**c) Multi-Head Attention**

Uma única cabeça produz uma única distribuição de pesos. Várias cabeças projetam Q, K e V com matrizes aprendidas distintas ($W_i^Q, W_i^K, W_i^V$), permitindo focar ao mesmo tempo em diferentes tipos de relação (dependência sintática, correferência, posição) e em diferentes subespaços de representação:

$$\text{head}_i=\text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

As saídas das cabeças são concatenadas e projetadas por uma matriz final $W^O$:

$$\text{MultiHead}(Q,K,V)=\text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O$$

Com $h$ cabeças de dimensão $d_k=d_{\text{model}}/h$ o custo é aproximadamente o de uma atenção única de dimensão $d_{\text{model}}$, mas a representação captura uma gama mais rica de relações.
**Comparando as alternativas:** A troca os papéis de Q, K e V, omite a escala e a projeção final. C diz que Q, K e V são iguais, inverte o efeito da escala e soma as cabeças. D troca os papéis, escreve a fórmula errada e ignora as projeções por cabeça. E funde K e V, usa d_k como fator e nega as projeções por cabeça. **Logo, B.**

---

## onia-q061 · Questão 58 · Eixo 6 · mc · 10 pts

Um pesquisador deseja projetar uma CNN para classificar imagens médicas (radiografias de tórax) em 2 categorias: normal e pneumonia. O dataset contém apenas 500 imagens.

**a)** Descreva uma arquitetura CNN adequada para este problema, especificando: número de camadas convolucionais, tipo de pooling, e camadas densas finais. Justifique suas escolhas. (4 pts)

**b)** Explique como o transfer learning pode ser aplicado neste cenário. Nomeie uma arquitetura pré-treinada adequada e descreva as etapas de implementação. (3 pts)

**c)** O pesquisador quer aplicar data augmentation. Liste 4 técnicas de augmentação adequadas para imagens médicas e justifique por que cada uma é relevante neste domínio. (3 pts)

**Alternativas**

- **A)** Com 500 imagens, uma CNN leve (2–3 camadas convolucionais 3×3 com ReLU, max pooling 2×2 e dropout nas camadas densas) tende a generalizar melhor que uma rede muito profunda treinada do zero; o transfer learning com VGG16/ResNet50 congelando as convoluções e treinando só a nova cabeça densa, somado a data augmentation (rotação leve, flip horizontal, brilho/contraste e zoom), é adequado ao domínio.
- **B)** Como o dataset é pequeno, o ideal é uma CNN muito profunda (10+ camadas) sem dropout, treinada do zero, pois o ImageNet é de um domínio muito diferente de radiografias e não pode ser reaproveitado.
- **C)** O melhor é usar apenas average pooling global desde a primeira camada e uma saída com uma única unidade linear, porque a classificação normal × pneumonia é um problema de regressão.
- **D)** Em imagens médicas, o data augmentation deve incluir crop aleatório agressivo e grandes deslocamentos, pois qualquer região da radiografia é clinicamente equivalente.
- **E)** Transfer learning significa treinar a rede do zero e depois congelar todas as camadas, inclusive a cabeça nova de classificação; VGG16 não pode ser usada em radiografias porque aprendeu apenas classes do ImageNet.

**Resposta:** A

### Resolução

**a)** Arquitetura: 2–3 camadas convolucionais 3×3 com ReLU e filtros crescentes (32, 64, 128), max pooling 2×2 após cada convolução, flatten, uma densa de 128 neurônios com dropout e saída de 2 neurônios (softmax) ou 1 (sigmoid) para normal × pneumonia. Com 500 imagens, uma rede leve evita overfitting. **b)** Transfer learning: carregar VGG16/ResNet50 pré-treinada no ImageNet, congelar as convoluções, remover a cabeça original de 1000 classes, adicionar densa ReLU + dropout + saída binária e treinar apenas a cabeça nova. **c)** Data augmentation: rotação leve, flip horizontal, ajuste de brilho/contraste e zoom leve simulam variações de captura sem mudar o diagnóstico. A alternativa que resume corretamente essas escolhas é a A; B, C, D e E contradizem o dimensionamento para dataset pequeno, o mecanismo do transfer learning e a geometria da classificação.

---

## onia-q062 · Questão 56 · Eixo 6 · mc · 10 pts

Entrada 4×4:

$$\begin{bmatrix} 1 & 2 & 0 & 1 \\ 3 & 1 & 2 & 0 \\ 0 & 3 & 1 & 2 \\ 2 & 0 & 3 & 1 \end{bmatrix}$$

Filtro de borda vertical 3×3:

$$\begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}$$

**Passo 1: Convolução (valid padding)**

Com filtro 3×3 em entrada 4×4, a saída é (4-3+1) × (4-3+1) = 2×2.

Posição (0,0):
$(-1)(1) + (0)(2) + (1)(0) + (-1)(3) + (0)(1) + (1)(2) + (-1)(0) + (0)(3) + (1)(1)$
$= -1 + 0 + 0 - 3 + 0 + 2 + 0 + 0 + 1 = -1$

Posição (0,1):
$(-1)(2) + (0)(0) + (1)(1) + (-1)(1) + (0)(2) + (1)(0) + (-1)(3) + (0)(1) + (1)(2)$
$= -2 + 0 + 1 - 1 + 0 + 0 - 3 + 0 + 2 = -3$

Posição (1,0):
$(-1)(3) + (0)(1) + (1)(2) + (-1)(0) + (0)(3) + (1)(1) + (-1)(2) + (0)(0) + (1)(3)$
$= -3 + 0 + 2 + 0 + 0 + 1 - 2 + 0 + 3 = 1$

Posição (1,1):
$(-1)(1) + (0)(2) + (1)(0) + (-1)(3) + (0)(1) + (1)(2) + (-1)(0) + (0)(3) + (1)(1)$
$= -1 + 0 + 0 - 3 + 0 + 2 + 0 + 0 + 1 = -1$

Saída da convolução:

$$\begin{bmatrix} -1 & -3 \\ 1 & -1 \end{bmatrix}$$

**Passo 2: ReLU**

$ReLU(x) = max(0, x)$

$$\begin{bmatrix} max(0,-1) & max(0,-3) \\ max(0,1) & max(0,-1) \end{bmatrix} = \begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix}$$

**Passo 3: Max Pooling 2×2**

Com entrada 2×2 e pooling 2×2, a saída é 1×1.

$MaxPool = max(0, 0, 1, 0) = 1$

**Resultado final: [[1]]**

**Alternativas**

- **A)** [[0]]
- **B)** [[1]]
- **C)** [[2]]
- **D)** [[-1]]
- **E)** [[3]]

**Resposta:** B

### Resolução

Entrada 4×4, filtro 3×3, valid padding → saída 2×2.

**Convolução:**
- (0,0) = 1(−1)+2·0+0·1 + 3(−1)+1·0+2·1 + 0(−1)+3·0+1·1 = −1
- (0,1) = 2(−1)+0·0+1·1 + 1(−1)+2·0+0·1 + 3(−1)+1·0+2·1 = −3
- (1,0) = 3(−1)+1·0+2·1 + 0(−1)+3·0+1·1 + 2(−1)+0·0+3·1 = 1
- (1,1) = 1(−1)+2·0+0·1 + 3(−1)+1·0+2·1 + 0(−1)+3·0+1·1 = −1

Mapa: [[−1, −3], [1, −1]].

**ReLU:** [[0, 0], [1, 0]].

**Max pooling 2×2:** max(0, 0, 1, 0) = 1 → **[[1]]**.

Portanto, alternativa B.

---

## onia-q063 · Questão 03 · Eixo 5 · mc · 10 pts

Um engenheiro de ML está projetando um sistema de robô que aprende a andar em um labirinto. O robô pode explorar o labirinto tentando ações aleatórias (exploração) ou seguir a política que já conhece como melhor (explotação). Ele ouve que existem abordagens "on-policy" e "off-policy" no aprendizado por reforço. Qual das afirmações descreve CORRETAMENTE a diferença entre SARSA (on-policy) e Q-Learning (off-policy)?

**Alternativas**

- **A)** SARSA aprende com a política que está sendo seguida durante o treinamento (on-policy), enquanto Q-Learning aprende considerando a melhor ação possível independentemente da ação realmente tomada (off-policy).
- **B)** SARSA é sempre mais rápido que Q-Learning porque atualiza os valores Q apenas uma vez por episódio.
- **C)** Q-Learning não precisa de exploração, enquanto SARSA precisa de exploração em todos os passos.
- **D)** SARSA converge sempre para a solução ótima, enquanto Q-Learning pode ficar preso em mínimos locais.
- **E)** Não existe diferença prática entre SARSA e Q-Learning; ambos são algoritmos idênticos com notações diferentes.

**Resposta:** A

### Resolução

A atualização do SARSA usa a ação realmente escolhida pela política de comportamento: Q(s,a) ← Q(s,a) + α[r + γQ(s',a') − Q(s,a)]. A do Q-Learning usa a melhor ação hipotética: Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') − Q(s,a)]. Logo SARSA é on-policy e Q-Learning é off-policy, como diz a alternativa A.

B está incorreta: não há garantia de velocidade do SARSA, e ambos atualizam por passo, não por episódio. C está incorreta: explorar é necessário nos dois. D está incorreta: com exploração decrescente, SARSA converge ao ótimo, e Q-Learning não fica preso em mínimos locais em MDPs tabulares. E está incorreta: as atualizações diferem. Portanto, A.

---

## onia-q064 · Questão 59 · Eixo 5 · mc · 10 pts

No algoritmo K-Means, qual das seguintes opções descreve corretamente o critério de convergência?

**Alternativas**

- **A)** Quando todos os pontos de dados foram atribuídos a um cluster
- **B)** Quando os centróides não mudam de posição entre iterações (ou a mudança é menor que um limiar)
- **C)** Quando o número de clusters é igual ao número de pontos de dados
- **D)** Quando a soma dos quadrados internos atinge o valor máximo
- **E)** Quando a soma dos quadrados internos atinge um mínimo global, garantido para qualquer inicialização

**Resposta:** B

### Resolução

O K-Means alterna duas etapas: atribuir cada ponto ao centróide mais próximo e recalcular cada centróide como a média do cluster. A cada iteração a inércia (soma dos quadrados internos) não aumenta, e o algoritmo converge quando os centróides e as atribuições se estabilizam. Na prática, o critério é a mudança dos centróides abaixo de um limiar, exatamente a alternativa B.

A está incorreta: a atribuição de todos os pontos ocorre em toda iteração. C está incorreta: é uma configuração degenerada, não um critério. D está incorreta: o objetivo é minimizar, não maximizar, a soma dos quadrados internos. E está incorreta: não há garantia de mínimo global; a solução depende da inicialização. Portanto, B.

---

## onia-q065 · Questão 25 · Eixo 6 · mc · 10 pts

Em uma rede neural profunda para reconhecimento de fala, o time de ML observa que as ativações nas camadas intermediárias apresentam distribuições que mudam drasticamente ao longo do treinamento (Internal Covariate Shift). Qual técnica é especificamente projetada para mitigar esse problema e quais são seus dois principais benefícios?

**Alternativas**

- **A)** Dropout, que desativa neurônios aleatoriamente para evitar dependência excessiva.
- **B)** Data Augmentation, que aumenta o dataset para evitar overfitting.
- **C)** Batch Normalization, que normaliza as ativações de cada mini-batch, permitindo taxas de aprendizado maiores e acelerando a convergência.
- **D)** Early Stopping, que interrompe o treinamento quando a perda de validação para de diminuir.
- **E)** Regularização L1, que promove sparsity nos pesos da rede.

**Resposta:** C

### Resolução

O Internal Covariate Shift é a mudança das distribuições das ativações intermediárias durante o treinamento. A técnica projetada especificamente para mitigá-lo é a Batch Normalization (alternativa C), que normaliza cada mini-batch e devolve escala/deslocamento aprendíveis. Dois benefícios: permite taxas de aprendizado maiores (mais estabilidade do gradiente) e acelera a convergência, além de regularizar.

A (dropout) atua desligando neurônios, não normalizando distribuições. B (data augmentation) aumenta os dados. D (early stopping) interrompe o treinamento. E (L1) induz sparsity nos pesos. Portanto, C.

---

## onia-q066 · Questão 36 · Eixo 6 · mc · 10 pts

Autoencoders são utilizados para detecção de anomalias. Qual é o princípio fundamental que permite essa detecção?

**Alternativas**

- **A)** Autoencoders classificam diretamente se uma entrada é normal ou anômala usando uma camada de saída binária.
- **B)** Autoencoders detectam anomalias porque são treinados de forma supervisionada com exemplos rotulados de dados normais e anômalos, aprendendo uma fronteira de decisão.
- **C)** Autoencoders usam clustering para agrupar dados normais e anômalos em clusters separados.
- **D)** Autoencoders geram dados sintéticos que substituem as anomalias nos dados de treinamento.
- **E)** Autoencoders aprendem a comprimir dados em uma representação de baixa dimensão e depois os reconstruem; anomalias, por serem diferentes dos dados de treinamento, apresentam erro de reconstrução elevado, permitindo sua detecção.

**Resposta:** E

### Resolução

Um autoencoder é treinado para a saída ser aproximadamente igual à entrada: o encoder comprime x em z de baixa dimensão e o decoder reconstrói x' de z. Com dados normais, o erro ||x − x'|| fica pequeno. Uma anomalia não segue a distribuição aprendida e tende a ser reconstruída mal, gerando erro alto; define-se um limiar sobre esse erro para a detecção. Isso é exatamente a alternativa E.

A está incorreta: não há camada de classificação binária; a detecção é derivada do erro. B está incorreta: o treino é não supervisionado, sem exemplos rotulados de anomalias. C está incorreta: não se trata de clustering. D está incorreta: não se geram dados sintéticos para substituir anomalias. Portanto, E.

---

## onia-q067 · Questão 57 · Eixo 6 · mc · 10 pts

Em uma Rede Neural Convolucional (CNN), as primeiras camadas aprendem padrões simples (bordas, texturas) enquanto as camadas mais profundas aprendem representações mais complexas (objetos, partes de objetos).

**a)** Explique o conceito de hierarquia de features em CNNs. Por que essa hierarquia é uma das razões pelas quais CNNs são eficientes para tarefas de visão computacional? (4 pts)

**b)** Compare a eficiência computacional de uma camada convolucional com uma camada fully connected (densa) para processar uma imagem de entrada de 224×224 pixels com 3 canais de cor. Considere uma camada convolucional com 64 filtros de 3×3 e uma camada densa equivalente. Qual tem mais parâmetros e por quê? (4 pts)

**c)** Explique por que a camada de pooling (max pooling ou average pooling) é importante para tornar a rede invariante a pequenas translações na imagem. (2 pts)

**Alternativas**

- **A)** A hierarquia permite que camadas iniciais aprendam bordas e texturas e as profundas combinem isso em partes e objetos, com pesos compartilhados; a convolução tem 1.792 parâmetros contra 9.633.856 da densa equivalente, e o pooling reduz a resolução espacial, tornando a representação robusta a pequenas translações.
- **B)** A hierarquia existe, mas não traz eficiência: a camada densa tem menos parâmetros porque cada neurônio enxerga apenas uma região da imagem.
- **C)** A convolução tem 64 × 3 × 3 × 3 = 1.728 parâmetros (sem bias), mais que os 9.633.856 da densa equivalente, por isso CNNs são menos eficientes.
- **D)** O pooling aumenta a resolução espacial e, por isso, torna a rede mais sensível a pequenas translações.
- **E)** Pesos compartilhados significam que cada filtro tem pesos diferentes em cada posição da imagem, o que aumenta o número de parâmetros em relação à camada densa.

**Resposta:** A

### Resolução

**a)** Hierarquia de features: camadas iniciais capturam bordas, linhas e texturas; intermediárias combinam em formas; profundas formam partes e objetos. É eficiente porque cada nível reutiliza o anterior, permite transfer learning e os filtros compartilham pesos, reduzindo parâmetros.

**b)** Convolução 64 filtros 3×3 em entrada com 3 canais: 64 × (3×3×3 + 1) = 1.792 parâmetros. Densa equivalente: 224×224×3 = 150.528 entradas; com 64 neurônios, 150.528 × 64 + 64 = 9.633.856 parâmetros. A densa tem ~5.376 vezes mais, porque conecta cada neurônio a todos os pixels, enquanto a convolução é local e compartilha pesos.

**c)** O pooling reduz a resolução espacial agregando vizinhanças; pequenos deslocamentos do objeto mudam pouco o máximo/média da região, dando invariância a translações.

Portanto, alternativa A.

---

## onia-q068 · Questão 20 · Eixo 5 · mc · 10 pts

Em um problema de classificação binária, um cientista de dados está comparando Logistic Regression, Random Forest e Gradient Boosting. O dataset tem 10.000 amostras, 50 features e 30% dos dados possuem valores faltantes. Qual abordagem de ensemble é mais robusta para lidar com valores faltantes sem pré-processamento extensivo?

**Alternativas**

- **A)** Bagging, pois ele treina múltiplos modelos em subconjuntos aleatórios dos dados e faz votação.
- **B)** Random Forest, pois ele treina múltiplas árvores de decisão que podem lidar com valores faltantes naturalmente através de partições.
- **C)** Stacking, pois ele combina previsões de múltiplos modelos usando um meta-modelo.
- **D)** Boosting, pois ele ajusta iterativamente os erros do modelo anterior.
- **E)** Voting Classifier, pois ele faz a média das previsões de diferentes algoritmos.

**Resposta:** B

### Resolução

O enunciado pede o ensemble mais robusto a valores faltantes sem pré-processamento extensivo. Árvores de decisão lidam com faltantes por partições, e o Random Forest (B) herda essa propriedade somada à redução de variância pelo ensemble, além de robustez a outliers e escala.

A (bagging) é a técnica de amostragem genérica, não um tratamento de faltantes. C (stacking) combina previsões, mas não trata faltantes por si. D (boosting) usa árvores sequenciais que corrigem erros, mas é tipicamente mais sensível a ruído e faltantes. E (voting) só agrega previsões. Portanto, B.

---

## onia-q069 · Questão 52 · Eixo 5 · mc · 10 pts

Em um ambiente de aprendizado por reforço, um agente aprende uma política ótima em um grid world. O pesquisador deseja comparar SARSA (on-policy) e Q-Learning (off-policy).

**a)** Explique a diferença fundamental entre SARSA e Q-Learning no que diz respeito à política usada para selecionar ações durante o aprendizado. (3 pts)

**b)** Em um ambiente com armadilhas (estados com recompensa altamente negativa), qual algoritmo — SARSA ou Q-Learning — tende a aprender uma política mais "cautelosa"? Justifique. (4 pts)

**c)** O agente utiliza ε-greedy com ε = 0.1. Explique como a política de comportamento (behavior policy) difere da política alvo (target policy) no Q-Learning. (3 pts)

**Alternativas**

- **A)** SARSA é on-policy: atualiza Q com a ação realmente escolhida pela política ε-greedy, o que o torna mais cauteloso perto de armadilhas; Q-Learning é off-policy: atualiza com max Q. Com ε-greedy, a política de comportamento explora, mas a política alvo do Q-Learning é gulosa.
- **B)** SARSA é off-policy e Q-Learning é on-policy; SARSA é mais agressivo porque usa max Q na atualização.
- **C)** Ambos são on-policy; a única diferença é que SARSA usa ε = 0 e Q-Learning usa ε = 0,1.
- **D)** SARSA converge mais rápido porque usa a política de comportamento como alvo; Q-Learning é cauteloso porque penaliza estados negativos diretamente.
- **E)** Não há diferença de política entre os dois: ambos atualizam com a mesma ação; a cautela do SARSA vem de um fator de desconto maior.

**Resposta:** A

### Resolução

**a)** SARSA é on-policy: usa a mesma política ε-greedy para escolher e para atualizar, Q(s,a) ← Q(s,a) + α[r + γQ(s',a') − Q(s,a)]. Q-Learning é off-policy: atualiza com o máximo, Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') − Q(s,a)], mesmo seguindo uma política exploratória.

**b)** O SARSA tende a ser mais cauteloso: como o alvo inclui a chance ε de uma ação aleatória, estados vizinhos de armadilhas recebem valor menor e o agente aprende a evitá-los, aceitando caminhos mais longos. O Q-Learning assume comportamento guloso e pode preferir o caminho ótimo que passa perto da armadilha.

**c)** Com ε = 0,1, a política de comportamento é ε-greedy (10% aleatória), enquanto a política alvo do Q-Learning é gulosa (max Q). O agente age explorando, mas aprende como se não explorasse.

Portanto, alternativa A.

---

## onia-q070 · Questão 68 · Eixo 5 · mc · 10 pts

Em Processamento de Linguagem Natural, o TF-IDF é usado para ponderar termos em documentos. Qual é a interpretação CORRETA do valor IDF (Inverse Document Frequency)?

**Alternativas**

- **A)** IDF mede a frequência absoluta de um termo em um documento.
- **B)** IDF penaliza termos que aparecem em muitos documentos, aumentando o peso de termos raros e informativos.
- **C)** IDF mede a similaridade semântica entre dois termos.
- **D)** IDF normaliza a contagem de termos pelo tamanho do documento.
- **E)** IDF atribui peso maior a termos que aparecem em muitos documentos, pois termos frequentes são mais representativos do corpus.

**Resposta:** B

### Resolução

O TF-IDF pondera o termo por TF(t,d) × IDF(t), com IDF(t) = log(N/df(t)), onde N é o total de documentos e df(t) o número de documentos que contêm t. Quanto maior df(t), menor o IDF: termos onipresentes são pouco discriminantes. Termos raros recebem IDF alto e dominam a representação.

A descreve o TF (frequência no documento). C descreve similaridade semântica (por exemplo, cosine similarity entre vetores). D descreve normalização pelo comprimento. E inverte o sinal do IDF. Portanto, B.

---

## onia-q071 · Questão 81 · Eixo 4 · mc · 10 pts

Uma empresa deseja implantar um modelo de classificação de imagens como uma API. O modelo recebe imagens, processa e retorna previsões. O tráfego é altamente variável (picos ocasionais e longos períodos de inatividade).

**a)** Explique o conceito de Function-as-a-Service (FaaS) e como se aplica a este cenário. (3 pts)

**b)** Quais são as duas principais vantagens do modelo serverless em comparação com um servidor EC2 tradicional para este caso de uso? (4 pts)

**c)** Qual é a principal limitação do serverless para este caso de uso específico (processamento de modelo de deep learning)? (3 pts)

**Alternativas**

- **A)** FaaS é um modelo serverless em que a nuvem gerencia a infraestrutura e o desenvolvedor só escreve a função; para esta API, as vantagens sobre EC2 são a escalabilidade automática e o pagamento por uso, e a principal limitação para deep learning é o limite de tempo de execução e o tamanho do pacote de deploy, agravado pelo cold start ao carregar o modelo.
- **B)** FaaS exige que o desenvolvedor gerencie o sistema operacional e os servidores virtuais; as vantagens sobre EC2 são o maior controle e o custo fixo mensal, e a limitação é não suportar Python.
- **C)** Serverless é vantajoso porque mantém o servidor ligado 24/7, garantindo latência constante; sua limitação é não permitir escalabilidade automática.
- **D)** A principal vantagem do serverless é o cold start menor para modelos grandes; a limitação é não cobrar por uso.
- **E)** FaaS e EC2 são equivalentes em escalabilidade e cobrança; a única diferença é o nome do serviço.

**Resposta:** A

### Resolução

**a)** FaaS (Function-as-a-Service) é computação serverless: o provedor gerencia servidores, SO e escalonamento; o desenvolvedor escreve só a função que processa a requisição. Neste cenário, cada chamada da API dispara uma função que recebe a imagem, carrega o modelo e devolve a previsão, sem recurso ocioso.

**b)** Vantagens sobre EC2: escalabilidade automática (instâncias sobem/descem com o tráfego) e pagamento por uso (nada se paga na inatividade, ao contrário da instância EC2 ligada 24/7).

**c)** Limitação para deep learning: limites de tempo de execução e de tamanho do pacote de deploy, somados ao cold start de carregar pesos grandes a cada nova instância, elevando a latência.

Portanto, alternativa A.

---

## onia-q072 · Questão 13 · Eixo 5 · mc · 10 pts

Em um projeto de recomendação de filmes, um cientista de dados está avaliando diferentes abordagens de filtragem colaborativa. Ele percebe que muitos usuários avaliaram apenas alguns filmes, gerando uma matriz de usuários-filmes extremamente esparsa. Qual das afirmações descreve CORRETAMENTE o problema de "sparsity" em sistemas de recomendação e sua consequência?

**Alternativas**

- **A)** Sparsity significa que o sistema recomenda apenas filmes populares, ignorando preferências individuais dos usuários.
- **B)** Sparsity indica que a matriz de utilidade tem muitos valores zerados (avaliações faltantes), o que dificulta encontrar vizinhos similares e degrada a qualidade das recomendações.
- **C)** Sparsity é causada pelo uso de muitas features no modelo, levando a overfitting.
- **D)** Sparsity é resolvida aumentando o número de usuários, pois mais dados sempre resolvem o problema.
- **E)** Sparsity não afeta sistemas de recomendação baseados em conteúdo, apenas os baseados em filtragem colaborativa.

**Resposta:** B

### Resolução

A matriz de utilidade usuários × itens tem dimensão U × I, mas só uma fração minúscula das células é observada: é a esparsidade. Na filtragem colaborativa, a similaridade entre usuários/itens é estimada pela coocorrência; com poucas avaliações por usuário, a sobreposição é pequena e a vizinhança fica ruidosa, piorando as recomendações. Essa é a alternativa B.

A descreve viés de popularidade. C confunde esparsidade com excesso de features/overfitting. D é falsa: aumentar usuários não reduz necessariamente a proporção de faltantes. E é falsa: qualquer abordagem que dependa de interações sofre com esparsidade. Portanto, B.

---

## onia-q073 · Questão 32 · Eixo 5 · mc · 10 pts

Um engenheiro está comparando dois modelos de classificação para detecção de fraudes em transações bancárias. O Modelo A obtém 95% de precisão e 40% de recall, enquanto o Modelo B obtém 60% de precisão e 92% de recall. O sistema deve priorizar a detecção do maior número de fraudes possíveis, mesmo que isso gere mais falsos positivos. Qual modelo é mais adequado e por quê?

**Alternativas**

- **A)** Modelo A, pois possui maior precisão, garantindo que as fraudes detectadas sejam realmente fraudes.
- **B)** Modelo B, pois possui maior recall, detectando a maior proporção de fraudes verdadeiras, o que é mais importante quando o custo de uma fraude não detectada é alto.
- **C)** Ambos são igualmente adequados, pois a precisão e o recall são complementares e devem ser balanceados sempre.
- **D)** Modelo A, pois a precisão é sempre mais importante que o recall em qualquer cenário de classificação.
- **E)** Modelo B, pois certamente possui maior acurácia geral, já que recall alto implica acurácia alta.

**Resposta:** B

### Resolução

Recall = VP/(VP+FN) mede a fração de fraudes detectadas. O Modelo A detecta 40% e o B detecta 92%. Como o enunciado prioriza não deixar fraudes passarem, mesmo com falsos positivos, o critério decisivo é o recall: Modelo B, alternativa B.

A está incorreta: maior precisão não compensa perder 60% das fraudes. C está incorreta: o próprio enunciado define a prioridade. D está incorreta: não há dominance universal da precisão. E está incorreta: acurácia não foi dada e um recall alto não garante acurácia alta. Portanto, B.

---

## onia-q074 · Questão 24 · Eixo 6 · mc · 10 pts

Considere as seguintes frases para processamento por um BERT:

- Frase 1: "O gato sentou no tapete"
- Frase 2: "O cachorro dormiu no sofá"

**a)** Realize a tokenização WordPiece para cada frase. Considere que o vocabulário contém as palavras: "o", "gato", "sent", "##ou", "##n", "no", "tap", "##ete", "cach", "##orro", "dor", "##miu", "so", "##fá". (4 pts)

**b)** Adicione os tokens especiais [CLS] e [SEP]. (2 pts)

**c)** Crie os segment embeddings (segmento 0 para a Frase 1, segmento 1 para a Frase 2). (2 pts)

**d)** Compute o attention mask. Quantos tokens no total são processados? (2 pts)

**Alternativas**

- **A)** Frase 1: o, gato, sent, ##ou, ##n, no, tap, ##ete; Frase 2: o, cach, ##orro, dor, ##miu, no, so, ##fá. Com [CLS] + Frase 1 + [SEP] + Frase 2 + [SEP] são 19 tokens, todos com attention mask 1, segmento 0 na Frase 1 e segmento 1 na Frase 2.
- **B)** Frase 1: o, gato, sent, ##ou, ##n, no, tap, ##ete; Frase 2: o, cach, ##orro, dor, ##miu, no, so, ##fá. Contando [CLS] e [SEP] duas vezes por frase, são 22 tokens, com attention mask 1.
- **C)** Frase 1: o, gato, sen, ##tou, no, tap, ##ete; Frase 2: o, cach, ##orro, dor, ##miu, no, so, ##fá. Com [CLS] + Frase 1 + [SEP] + Frase 2 + [SEP] são 18 tokens.
- **D)** Frase 1: o, gato, sent, ##ou, ##n, no, tap, ##ete; Frase 2: o, cach, ##orro, dor, ##miu, no, so, ##fá. Contando apenas os tokens de palavras, são 16 tokens, sem [CLS] e [SEP].
- **E)** Frase 1: o, gato, sent, ##ou, ##n, no, tap, ##ete; Frase 2: o, cach, ##orro, dor, ##miu, no, so, ##fá. Com [CLS] + Frase 1 + [SEP] + Frase 2 + [SEP] são 20 tokens, com segment embeddings 0 em todos os tokens.

**Resposta:** A

### Resolução

**a)** WordPiece com o vocabulário dado.
- Frase 1 "O gato sentou no tapete": o | gato | sent + ##ou + ##n | no | tap + ##ete → 8 tokens.
- Frase 2 "O cachorro dormiu no sofá": o | cach + ##orro | dor + ##miu | no | so + ##fá → 8 tokens.

**b)** No formato de par do BERT: [CLS] + Frase 1 + [SEP] + Frase 2 + [SEP].

**c)** Segment embeddings: 0 para [CLS], os 8 tokens da Frase 1 e o primeiro [SEP]; 1 para os 8 tokens da Frase 2 e o segundo [SEP].

**d)** Sem padding, a attention mask tem 1 em todas as posições: total = 1 + 8 + 1 + 8 + 1 = 19 tokens.

Portanto, alternativa A.

---

## onia-q075 · Questão 61 · Eixo 6 · mc · 10 pts

No contexto de transfer learning, qual é a diferença fundamental entre **fine-tuning** e **feature extraction**?

**Alternativas**

- **A)** Fine-tuning retoma todos os pesos da rede; feature extraction retoma apenas os pesos da última camada
- **B)** Fine-tuning congela todas as camadas exceto a última; feature extraction re-treina todas as camadas
- **C)** Feature extraction usa apenas os pesos da primeira camada; fine-tuning usa todos os pesos
- **D)** Fine-tuning retreina (todas ou parte das) camadas pré-treinadas; feature extraction usa a rede pré-treinada como extrator de características, treinando apenas a(s) última(s) camada(s)
- **E)** Fine-tuning só se aplica a imagens e feature extraction só a texto, pois o congelamento depende do tipo de dado

**Resposta:** D

### Resolução

Feature extraction: a rede pré-treinada é congelada e usada como extrator; só a nova cabeça de classificação é treinada. Fine-tuning: parte ou todas as camadas são descongeladas e retreinadas com o novo dataset (eventualmente com learning rate menor). Isso corresponde à alternativa D.

A está incorreta: fine-tuning não retoma todos os pesos necessariamente, e feature extraction não treina só a última camada no sentido de retomá-la. B está incorreta: inverte os conceitos. C está incorreta: feature extraction usa todas as camadas, não apenas a primeira. E está incorreta: não há restrição por modalidade. Portanto, D.

---

## onia-q076 · Questão 06 · Eixo 6 · mc · 10 pts

Em Processamento de Linguagem Natural, existem diferentes formas de representar palavras como vetores. Qual das alternativas descreve CORRETAMENTE a diferença entre Bag of Words (BoW) e Word2Vec?

**Alternativas**

- **A)** BoW gera vetores densos que capturam relações semânticas, enquanto Word2Vec gera vetores esparsos baseados em contagem.
- **B)** BoW gera vetores esparsos baseados em frequência de palavras sem capturar semântica, enquanto Word2Vec gera vetores densos de baixa dimensão que capturam relações semânticas e contextuais.
- **C)** BoW e Word2Vec produzem exatamente o mesmo tipo de representação, diferindo apenas no tamanho do vocabulário.
- **D)** Word2Vec requer dados rotulados para treinamento, enquanto BoW é não-supervisionado.
- **E)** BoW é capaz de capturar a ordem das palavras na frase, enquanto Word2Vec perde essa informação.

**Resposta:** B

### Resolução

Bag of Words representa um documento pela contagem de cada palavra do vocabulário: vetor esparso, alto dimensional, sem semântica. Word2Vec aprende embeddings densos e de baixa dimensão a partir de contextos vizinhos, de modo que palavras usadas em contextos parecidos têm vetores próximos (rei − homem + mulher ≈ rainha). Essa é a alternativa B.

A inverte os conceitos. C é falsa: as representações diferem em natureza, não só em vocabulário. D é falsa: Word2Vec é não supervisionado. E é falsa: BoW não captura ordem. Portanto, B.

---

## onia-q077 · Questão 78 · Eixo 6 · mc · 10 pts

Um Transformer é utilizado para traduzir frases do inglês para o português.

**a)** Qual componente do Transformer é responsável por permitir que a rede "preste atenção" a diferentes partes da frase de entrada ao gerar cada palavra da frase de saída? (2 pts)

**b)** Explique a diferença entre self-attention e cross-attention neste contexto. (4 pts)

**c)** Por que a Positional Encoding é necessária em Transformers, ao contrário de RNNs? (4 pts)

**Alternativas**

- **A)** O cross-attention do decoder: as queries vêm do decoder e as chaves/valores do encoder, ligando cada palavra gerada à entrada; o self-attention é intra-sequência (Q, K, V da mesma sequência); a positional encoding é necessária porque o Transformer processa todos os tokens em paralelo e a atenção é invariante à permutação, ao contrário das RNNs, que processam em sequência.
- **B)** O self-attention do decoder liga a saída à entrada (Q do decoder, K/V do encoder); o cross-attention é intra-sequência; a positional encoding não é necessária, pois a atenção já codifica a ordem.
- **C)** A feed-forward network presta atenção às palavras de entrada; a positional encoding substitui o embedding das palavras.
- **D)** A positional encoding é necessária apenas em RNNs; Transformers usam máscara causal, que já fornece a ordem.
- **E)** Cross-attention e self-attention são sinônimos; a positional encoding é usada apenas para evitar overfitting.

**Resposta:** A

### Resolução

**a)** O cross-attention do decoder: Q vem da saída já gerada, K e V do encoder, permitindo olhar a frase de entrada ao gerar cada palavra.

**b)** Self-attention: Q, K, V da mesma sequência (relações dentro do inglês ou dentro do português já gerado). Cross-attention: Q do decoder, K/V do encoder (relação entre saída e entrada).

**c)** Transformers processam todos os tokens em paralelo; a atenção é invariante à ordem dos tokens, então sem sinal posicional a frase seria um saco de palavras. RNNs processam sequencialmente, carregando a ordem no próprio fluxo. A positional encoding soma senos/cossenos (ou embeddings posicionais) aos embeddings.

Portanto, alternativa A.

---

## onia-q078 · Questão 35 · Eixo 5 · mc · 10 pts

O algoritmo K-NN (K-Nearest Neighbors) é classificado como um algoritmo de aprendizado "lazy" (preguiçoso).

**a)** O que significa dizer que um algoritmo é "lazy" no contexto de aprendizado de máquina? (3 pts)

**b)** Compare K-NN com uma SVM em termos de fase de treinamento e fase de teste. (4 pts)

**c)** Qual é a principal desvantagem computacional de K-NN quando o dataset é muito grande? (3 pts)

**Alternativas**

- **A)** Lazy significa que o K-NN não constrói modelo explícito no treino, apenas armazena os dados; no teste ele calcula distâncias a todos os N pontos (custo O(N·d) por predição), enquanto a SVM resolve uma otimização no treino e prediz rapidamente no teste.
- **B)** Lazy significa que o K-NN treina lentamente um modelo linear; no teste é rápido, pois só aplica o hiperplano; a SVM é rápida no treino e lenta no teste.
- **C)** Lazy significa que o K-NN usa menos features; sua principal desvantagem em datasets grandes é o overfitting, não o custo de predição.
- **D)** K-NN e SVM têm a mesma complexidade de treino e teste; a única diferença é que a SVM é probabilística.
- **E)** Lazy significa que o K-NN só funciona com K = 1; a principal desvantagem em datasets grandes é o tempo de treino, que cresce com N.

**Resposta:** A

### Resolução

**a)** Lazy (aprendizado baseado em instâncias) = adiar o trabalho: o treino só memoriza as instâncias, sem ajustar parâmetros; a generalização acontece na consulta.

**b)** K-NN: treino O(1) (armazenar), teste O(N·d) por consulta (distâncias + seleção dos K vizinhos). SVM: treino resolve um problema de otimização (custoso, superlinear em N), teste O(nº de vetores de suporte · d), tipicamente rápido. Perfis inversos.

**c)** Com N grande, cada predição percorre todo o dataset, além do custo de memória para armazená-lo.

Portanto, alternativa A.

---

## onia-q079 · Questão 38 · Eixo 5 · mc · 10 pts

Em sistemas de recomendação, o "cold start" é um desafio conhecido. Qual situação descreve CORRETAMENTE o problema de cold start?

**Alternativas**

- **A)** O sistema de recomendação demora muito para carregar quando há muitos usuários.
- **B)** O sistema não consegue fazer recomendações relevantes para novos usuários ou novos itens que possuem pouca ou nenhuma interação anterior.
- **C)** O sistema para de funcionar quando a base de dados atinge um tamanho máximo.
- **D)** O sistema recomenda apenas itens populares, ignorando preferências individuais.
- **E)** O sistema sofre de overfitting, pois memoriza as preferências dos usuários existentes e não consegue generalizar para novos.

**Resposta:** B

### Resolução

O cold start ocorre quando não há dados de interação para um usuário ou item recém-chegado: a matriz de utilidade não tem linhas/colunas com valores, e a similaridade não pode ser estimada. Resultado: recomendações genéricas ou impossíveis. É a alternativa B.

A fala de desempenho de carregamento. C fala de limite técnico. D fala de viés de popularidade. E fala de overfitting, que é a memorização dos dados existentes com má generalização. Nenhuma é cold start. Portanto, B.

---

## onia-q080 · Questão 29 · Eixo 6 · mc · 10 pts

Considere um modelo com 3 pesos: w₁ = 2, w₂ = −1, w₃ = 0.5. O hiperparâmetro de regularização é λ = 0.1.

**a)** Compute a penalidade L1: λ(|w₁| + |w₂| + |w₃|). (2 pts)

**b)** Compute a penalidade L2: λ(w₁² + w₂² + w₃²). (2 pts)

**c)** Qual das duas regularizações promove sparsity (pesos exatamente iguais a zero)? Explique por quê, considerando a forma das funções de penalidade. (4 pts)

**d)** Se aplicarmos regularização L1 com λ muito alto, quais pesos provavelmente serão zerados primeiro — os maiores ou os menores? Justifique. (2 pts)

**Alternativas**

- **A)** L1 = 0,35; L2 = 0,525; a regularização L1 promove sparsity porque sua penalidade tem forma de losango (vértices sobre os eixos) e derivada constante; com λ alto, os pesos menores em magnitude são zerados primeiro.
- **B)** L1 = 0,525; L2 = 0,35; a regularização L2 promove sparsity porque sua penalidade tem forma de losango; os pesos maiores são zerados primeiro.
- **C)** L1 = 0,35; L2 = 0,525; a regularização L2 promove sparsity porque sua derivada é constante; os pesos maiores são zerados primeiro.
- **D)** L1 = 0,7; L2 = 0,525; ambas promovem sparsity igualmente; qualquer peso pode ser zerado primeiro.
- **E)** L1 = 0,35; L2 = 1,05; a regularização L1 promove sparsity porque empurra todos os pesos para o valor 1; os menores são zerados primeiro.

**Resposta:** A

### Resolução

**a)** L1 = λ(|w1| + |w2| + |w3|) = 0,1 × (2 + 1 + 0,5) = 0,1 × 3,5 = **0,35**.

**b)** L2 = λ(w1² + w2² + w3²) = 0,1 × (4 + 1 + 0,25) = 0,1 × 5,25 = **0,525**.

**c)** A L1 (Lasso) promove sparsity: o contorno da penalidade é um losango (hipercubo em dimensões maiores) com vértices sobre os eixos, e a curva de nível do custo tende a tangenciar um vértice, onde coordenadas são exatamente zero. A derivada da L1 é ±λ, constante, enquanto a da L2 é 2λw, que vai a zero quando w → 0, então a L2 apenas encolhe os pesos.

**d)** Com λ alto, os pesos menores em magnitude zeram primeiro: contribuem pouco para reduzir o erro, e o custo λ supera o benefício de mantê-los.

Portanto, alternativa A.

---

## onia-q081 · Questão 99 · Eixo 6 · mc · 10 pts

Em processamento de linguagem natural (NLP), qual técnica é usada para lidar com a variação das palavras (e.g., "correr", "correndo", "correu")?

**Alternativas**

- **A)** Stemming e Lemmatização
- **B)** One-Hot Encoding
- **C)** Pooling
- **D)** Batch Normalization
- **E)** Tokenização e Padding

**Resposta:** A

### Resolução

**Resolução:** a variação morfológica aparece quando a mesma palavra assume formas diferentes. O stemming aplica regras de remoção de sufixos: "correndo" → "corr", "correu" → "corr", "correr" → "corr". A lematização usa análise morfológica e dicionário para chegar ao lema: "correu" → "correr", "correndo" → "correr". Nos dois casos, formas da mesma palavra convergem para uma representação comum, reduzindo vocabulário e ruído em busca e classificação de texto. As demais técnicas não atacam essa variação: one-hot cria um vetor esparso por token (cada forma continua distinta e ortogonal), pooling agrega ativações em CNNs, batch normalization normaliza ativações no treino, e tokenização com padding apenas segmenta e alinha sequências. Portanto, a alternativa que responde corretamente é a A.

---

## onia-q082 · Questão 85 · Eixo 6 · mc · 10 pts

Um pesquisador está treinando word embeddings usando o modelo Word2Vec em um corpus em português. Ele observa que os vetores das palavras "rei" e "rainha" estão próximos no espaço vetorial, assim como "homem" e "mulher".

**a)** Explique como o modelo Word2Vec aprende representações vetoriais para palavras a partir de um corpus de texto, descrevendo brevemente a arquitetura do modelo (skip-gram ou CBOW). (3 pts)

**b)** Explique a famosa operação vetorial: $\vec{rei} - \vec{homem} + \vec{mulher} \approx \vec{rainha}$. Por que essa operação captura relações semânticas? (3 pts)

**c)** Cite uma limitação dos word embeddings estáticos (como Word2Vec) e explique como modelos como o BERT resolvem essa limitação. (4 pts)

**Assinale a alternativa que sintetiza CORRETAMENTE as respostas dos itens acima.**

**Alternativas**

- **A)** O Word2Vec aprende embeddings pela hipótese distribucional (CBOW prevê a palavra central a partir do contexto; skip-gram prevê o contexto a partir da palavra central); a aritmética vetorial funciona porque direções no espaço codificam relações semânticas consistentes; e, como embeddings estáticos atribuem um único vetor por palavra, modelos como o BERT os superam ao gerar representações contextuais com atenção bidirecional.
- **B)** O Word2Vec aprende embeddings de forma supervisionada com rótulos manuais (CBOW prevê o contexto a partir da palavra central; skip-gram prevê a palavra central a partir do contexto); a aritmética vetorial funciona porque os vetores são normalizados; e o BERT apenas concatena embeddings estáticos do Word2Vec.
- **C)** O Word2Vec aprende embeddings pela hipótese distribucional, mas CBOW e skip-gram são sinônimos; a operação rei − homem + mulher ≈ rainha funciona porque o espaço vetorial tem dimensão exatamente 3; e o BERT não resolve a polissemia porque também é estático.
- **D)** O Word2Vec usa a hipótese distribucional; porém, a operação vetorial citada só funcionaria se os vetores fossem one-hot; e o BERT resolve a limitação dos embeddings estáticos porque usa convolução em vez de atenção.
- **E)** O Word2Vec prevê apenas palavras adjacentes com rótulos; a direção homem → mulher codifica a relação de número (singular/plural); e o BERT resolve a polissemia porque gera o mesmo vetor para todas as ocorrências de uma palavra.

**Resposta:** A

### Resolução

**a) Word2Vec:** parte da hipótese distribucional — palavras em contextos semelhantes têm significados semelhantes. No CBOW, o contexto (palavras vizinhas) entra na rede e tenta prever a palavra central; no skip-gram, a palavra central tenta prever cada palavra vizinha. A rede tem uma projeção linear e uma saída com softmax sobre o vocabulário; após o treino, os pesos da projeção são os embeddings.

**b) Aritmética vetorial:** direções no espaço de embeddings codificam relações. rei − homem remove a componente masculina associada a "rei" e + mulher adiciona a feminina; se a relação de gênero é aproximadamente a mesma direção para vários pares, o resultado cai perto de "rainha".

**c) Limitação e BERT:** embeddings estáticos atribuem um único vetor por palavra, ignorando polissemia (ex.: "banco" mobília vs. instituição). O BERT produz embeddings contextuais: cada ocorrência é representada pela saída de um Transformer bidirecional condicionada a toda a frase, gerando vetores diferentes para sentidos diferentes.

Logo, a síntese correta é a alternativa A.

---

## onia-q083 · Questão 79 · Eixo 7 · mc · 10 pts

Uma empresa de entretenimento deseja gerar rostos fotorealistas usando uma GAN (Generative Adversarial Network). Durante o treinamento, o gerador começa a produzir sempre o mesmo rosto, independentemente do ruído de entrada.

**a)** Qual é o nome do fenômeno descrito acima? Explique sua causa. (3 pts)

**b)** Explique o mecanismo de treinamento de uma GAN: qual é o objetivo do gerador e qual é o objetivo do discriminador, e como eles treinam alternadamente. (4 pts)

**c)** Cite e explique duas técnicas utilizadas para prevenir o fenômeno descrito no item (a). (3 pts)

**Assinale a alternativa que sintetiza CORRETAMENTE as respostas dos itens acima.**

**Alternativas**

- **A)** O fenômeno é o mode collapse, causado por um gerador que encontra uma saída que engana o discriminador e deixa de cobrir a diversidade da distribuição real; na GAN, o gerador busca produzir amostras realistas enquanto o discriminador busca distingui-las das reais, treinados alternadamente; e técnicas como minibatch discrimination e feature matching ajudam a preservar a diversidade.
- **B)** O fenômeno é o overfitting do discriminador, causado por um dataset pequeno; o gerador busca enganar o discriminador e o discriminador busca copiar o gerador, treinados simultaneamente no mesmo passo; e a única solução é aumentar a taxa de aprendizado.
- **C)** O fenômeno é vanishing gradient, causado pela saturação da sigmoid; o gerador busca classificar imagens e o discriminador busca gerá-las, em papéis invertidos; e técnicas como dropout e batch normalization previnem o colapso.
- **D)** O fenômeno é mode collapse, causado pelo excesso de diversidade no ruído de entrada; o discriminador busca enganar o gerador; e técnicas como aumentar o batch size e remover o ruído resolvem.
- **E)** O fenômeno é a explosão do gradiente, causada por pesos grandes; o gerador e o discriminador otimizam a mesma função de perda; e a solução é treinar apenas o gerador.

**Resposta:** A

### Resolução

**a)** O fenômeno é o **mode collapse** (colapso de modos). O gerador encontra uma saída "fácil" que engana o discriminador e passa a gerá-la sempre (ou quase), em vez de cobrir a diversidade da distribuição real; sem punição para a falta de diversidade, não há incentivo para variar.

**b)** A GAN tem dois componentes que competem. O **gerador** recebe ruído e gera amostras; seu objetivo é enganar o discriminador, fazendo-o classificá-las como reais. O **discriminador** recebe amostras reais e falsas; seu objetivo é separá-las corretamente. Treina-se alternadamente: um passo atualiza o discriminador com reais e falsas, o outro atualiza o gerador usando o gradiente que atravessa o discriminador, repetindo até o equilíbrio.

**c)** Duas técnicas: **minibatch discrimination** (o discriminador olha o conjunto do minibatch e detecta baixa diversidade entre as amostras geradas, penalizando o gerador) e **feature matching** (o gerador é treinado para aproximar estatísticas das features internas das amostras reais e geradas, em vez de só a saída binária).

Logo, a alternativa que sintetiza corretamente é a A.

---

## onia-q084 · Questão 98 · Eixo 6 · mc · 10 pts

Em um problema de processamento de linguagem natural (NLP) onde se deseja classificar e-mails como spam ou não spam, qual técnica de representação de texto preserva melhor a informação semântica das palavras?

**Alternativas**

- **A)** Bag of Words (Bolsa de Palavras)
- **B)** TF-IDF
- **C)** Word Embeddings (e.g., Word2Vec)
- **D)** One-Hot Encoding
- **E)** N-Grams

**Resposta:** C

### Resolução

**Resolução:** para classificar spam, comparam-se as representações. BoW conta frequências, ignorando ordem e significado; TF-IDF pondera as contagens pela raridade, mas continua sendo contagem; one-hot cria vetores esparsos e ortogonais, sem similaridade entre palavras; N-grams capturam apenas sequências locais. Word embeddings, ao contrário, aprendem vetores densos a partir do contexto, de modo que "promoção" e "oferta" ficam próximos no espaço vetorial, preservando informação semântica útil ao classificador. Portanto, a técnica que melhor preserva a semântica é a alternativa C.

---

## onia-q085 · Questão 14 · Eixo 5 · mc · 10 pts

Em um sistema de detecção de intrusão em rede, o cientista de dados observa que apenas 2% dos tráfegos registrados são maliciosos. Ele considera usar um autoencoder para detecção de anomalias. Qual é o princípio fundamental que permite ao autoencoder detectar tráfego malicioso?

**Alternativas**

- **A)** O autoencoder classifica diretamente se o tráfego é normal ou malicioso usando uma camada de saída binária.
- **B)** O autoencoder é treinado apenas com dados normais e reconstrói bem tráfego normal, mas apresenta alta perda de reconstrução para tráfego anômalo (malicioso).
- **C)** O autoencoder usa clustering para agrupar tráfego normal e malicioso em clusters separados.
- **D)** O autoencoder gera dados sintéticos que substituem os registros maliciosos nos dados de treinamento.
- **E)** O autoencoder reduz a dimensionalidade dos dados para que um classificador externo possa trabalhar melhor.

**Resposta:** B

### Resolução

**Resolução:** o autoencoder comprime a entrada em um gargalo e reconstrói: x → z → x̂, treinado com perda de reconstrução (ex.: erro quadrático). Treinado só com tráfego normal, aprende a variedade normal; para uma anomalia, z não a representa bem e x̂ difere muito, elevando a perda. Calibra-se um limiar pelo percentil da perda em um conjunto de validação normal (ex.: 95%) e sinaliza-se tráfego acima dele. Isso também lida com o desbalanceamento de 2%: não se usam exemplos maliciosos no treino. Logo, a afirmação correta é a B.

---

## onia-q086 · Questão 50 · Eixo 5 · mc · 10 pts

Em um Random Forest com 100 árvores, cada árvore é treinada com uma amostra diferente do conjunto de dados. Qual técnica está sendo utilizada e qual seu principal efeito?

**Alternativas**

- **A)** Boosting; cada árvore corrige os erros da anterior.
- **B)** Bagging; cada árvore é treinada com um subconjunto aleatório dos dados (com reposição), reduzindo a variância do modelo.
- **C)** Stacking; as previsões das árvores são combinadas por um meta-modelo.
- **D)** Feature bagging; cada árvore recebe apenas uma feature diferente.
- **E)** Cross-validation; cada árvore é avaliada em um fold diferente para estimar o desempenho geral.

**Resposta:** B

### Resolução

**Resolução:** cada árvore recebe uma amostra bootstrap de tamanho n, com reposição. A variância do ensemble com T árvores é ρσ² + (1−ρ)σ²/T: cai com T enquanto as árvores não forem perfeitamente correlacionadas (ρ < 1), e o subconjunto aleatório de features por split reduz ρ. Logo a técnica é bagging e o principal efeito é a redução de variância, o que corresponde à alternativa B.

---

## onia-q087 · Questão 22 · Eixo 5 · mc · 10 pts

Em um dataset desbalanceado com 950 exemplos da classe A e 50 exemplos da classe B, um classificador trivial que sempre prediz classe A obtém determinada acurácia. Qual é a acurácia desse classificador e por que a acurácia é uma métrica enganosa nesse caso?

**Alternativas**

- **A)** 95%; é enganosa porque não penaliza a incapacidade de detectar a classe minoritária, que pode ser a mais importante.
- **B)** 50%; é enganosa porque o dataset é pequeno demais para ser confiável.
- **C)** 5%; é enganosa porque o modelo erra todos os exemplos da classe majoritária.
- **D)** 95%; é confiável porque a maioria dos exemplos é classificada corretamente.
- **E)** 100%; é enganosa porque o classificador não aprendeu nada dos dados.

**Resposta:** A

### Resolução

**Resolução:** conta direta: 950 acertos da classe A + 0 acertos da classe B em 1000 exemplos → 950/1000 = 0,95 = 95%. O recall da classe B é 0/50 = 0. Métricas mais adequadas aqui: F1 macro, precisão/recall da minoria e PR-AUC. Logo, a alternativa correta é a A.

---

## onia-q088 · Questão 19 · Eixo 6 · mc · 10 pts

Em um modelo de atenção self-attention (como o Transformer), o mecanismo de atenção permite que cada token de uma sequência "olhe" para todos os outros tokens para construir sua representação. Qual das afirmações explica CORRETAMENTE por que o scaling division (dividir os scores por √dₖ) é necessário no Scaled Dot-Product Attention?

**Alternativas**

- **A)** O scaling é necessário para que os pesos de atenção sempre somem 1, garantindo uma distribuição de probabilidade válida.
- **B)** O scaling evita que os scores de produto escalar se tornem muito grandes quando a dimensão das chaves (dₖ) é alta, o que causaria gradientes muito pequenos após o softmax.
- **C)** O scaling normaliza os dados de entrada para que tenham média zero e variância um.
- **D)** O scaling é usado para reduzir a dimensionalidade das chaves e valores antes do cálculo da atenção.
- **E)** O scaling é necessário apenas quando se usa attention multi-head, não em attention single-head.

**Resposta:** B

### Resolução

**Resolução:** se q·k = Σᵢ qᵢkᵢ com qᵢ, kᵢ ~ N(0,1) independentes, então Var(q·k) = dₖ e o desvio é √dₖ. Com dₖ = 64, os scores têm desvio ~8; o softmax satura (e^8 contra e^0 dá peso 0,9997) e o gradiente p(1−p) se aproxima de zero. Dividindo por √dₖ, a variância volta a 1 e o softmax fica bem condicionado. É exatamente o que afirma a alternativa B.

---

## onia-q089 · Questão 80 · Eixo 7 · mc · 10 pts

Um time de NLP precisa avaliar um chatbot de atendimento ao cliente que responde perguntas frequentes. O chatbot já está em produção e recebe 10.000 interações por dia.

**a)** Proponha 4 métricas quantitativas adequadas para avaliar a qualidade do chatbot, explicando brevemente o que cada uma mede. (4 pts)

**b)** Além das métricas quantitativas, explique como um protocolo de avaliação qualitativa com humanos (human evaluation) poderia ser estruturado, definindo pelo menos 3 critérios de avaliação. (3 pts)

**c)** Explique por que apenas a acurácia (percentual de respostas corretas) não é suficiente para avaliar um chatbot, e qual problema pode surgir se o chatbot sempre responde "não sei". (3 pts)

**Assinale a alternativa que sintetiza CORRETAMENTE as respostas dos itens acima.**

**Alternativas**

- **A)** Combinar métricas quantitativas (F1 macro por intenção, Recall@k/MRR do componente de busca, latência p95 e taxa de escalonamento, CSAT automático) com avaliação humana cega e estratificada em critérios como corretude, fluência, utilidade/empatia e segurança; a acurácia isolada é insuficiente porque esconde o custo assimétrico dos erros, e um chatbot que sempre responde "não sei" zera o recall útil, transferindo o trabalho ao humano.
- **B)** Usar apenas acurácia, pois ela resume todas as dimensões relevantes; a avaliação humana é dispensável quando existe gabarito; e responder sempre "não sei" é aceitável porque nunca fornece informação errada.
- **C)** Maximizar o F1 micro por intenção, ignorando classes raras; a avaliação humana deve medir apenas latência; e a acurácia é suficiente porque o dataset é grande.
- **D)** Avaliar o chatbot apenas pela perplexidade do modelo de linguagem; a avaliação humana deve ser feita pelos próprios desenvolvedores sem escala nem concordância; e responder "não sei" aumenta a utilidade porque evita erros.
- **E)** Medir apenas a taxa de respostas que o próprio chatbot marca como resolvidas; usar a acurácia como critério único; e considerar ótimo o chatbot que sempre responde "não sei", pois suas raras respostas têm alta precisão.

**Resposta:** A

### Resolução

**a) Quatro métricas quantitativas:** (1) acurácia / taxa de acerto por intenção; (2) F1 macro por intenção, que dá peso igual a classes raras; (3) Recall@k ou MRR do componente de recuperação, medindo se a resposta certa está entre as primeiras recuperadas; (4) latência p50/p95 e taxa de escalonamento (complementadas por taxa de resolução no primeiro contato e CSAT automático por sentimento).

**b) Avaliação humana:** amostragem estratificada de conversas reais (por intenção e nível de confiança), cega quanto à versão, com duplas de avaliadores e concordância (kappa). Critérios: corretude (resolve a dúvida?), fluência/clareza, utilidade/empatia (tom adequado) e segurança (não inventa, não expõe dados, encaminha quando não sabe). Escala ordinal 1–5 por critério com guia de anotação e exemplos ancorados; um terceiro revisa divergências.

**c) Limites da acurácia:** ela agrega tudo em um número e esconde o custo assimétrico dos erros; com intenções desbalanceadas, acertar a majoritária infla o valor sem resolver as perguntas raras. Não distingue erro grave de leve, não mede relevância, tom nem latência. Se o chatbot sempre responde "não sei", o recall útil é zero: a acurácia pode parecer razoável porque "não sei" é aceitável em casos ambíguos, mas a resolução cai e o esforço é transferido ao humano.

Logo, a alternativa que sintetiza corretamente é a A.

---

## onia-q090 · Questão 16 · Eixo 5 · mc · 10 pts

Em um dataset de 50 features e 10.000 amostras, um cientista de dados aplica PCA (Principal Component Analysis) e descobre que as 5 primeiras componentes principais explicam 95% da variância total. Qual afirmação descreve CORRETAMENTE o que isso significa e qual é a implicação prática?

**Alternativas**

- **A)** As 5 primeiras componentes contêm 95% dos dados originais, portanto as outras 45 features são irrelevantes e devem ser removidas.
- **B)** As 5 primeiras componentes capturam 95% da variância dos dados, permitindo reduzir a dimensionalidade de 50 para 5 com perda mínima de informação.
- **C)** PCA garante que as 5 primeiras componentes são as features mais importantes para a tarefa de classificação.
- **D)** 95% das amostras do dataset são representadas corretamente pelas 5 primeiras componentes.
- **E)** O PCA eliminou 95% do ruído dos dados, melhorando a qualidade do modelo.

**Resposta:** B

### Resolução

**Resolução:** a variância total é a soma dos autovalores da matriz de covariância; as 5 primeiras componentes somam 0,95 dessa soma, e o erro de reconstrução esperado é ~5% da variância. Reduzir 50 → 5 dimensões mantém quase toda a informação, com ganho de custo e ruído. Mas atenção: componentes são misturas lineares das features, não features originais, e o PCA não usa rótulos. Logo, a implicação prática correta é a redução de dimensionalidade com perda mínima, ou seja, a alternativa B.

---

## onia-q091 · Questão 95 · Eixo 5 · mc · 10 pts

Em um problema de aprendizado por reforço, o agente precisa escolher entre explorar novas ações com recompensas incertas e explotar a ação que historicamente deu melhor resultado. Qual afirmação descreve CORRETAMENTE o trade-off exploração-explotacão?

**Alternativas**

- **A)** Exploração significa escolher a melhor ação conhecida; explotação significa tentar ações aleatórias.
- **B)** Exploração significa tentar novas ações para descobrir melhores recompensas; explotação significa reutilizar a melhor ação conhecida para acumular recompensa.
- **C)** O trade-off pode ser eliminado completamente com taxa de aprendizado suficientemente alta.
- **D)** O trade-off só existe em ambientes com recompensas determinísticas.
- **E)** Exploração e explotação são sinônimos: ambas significam escolher a ação de maior recompensa esperada.

**Resposta:** B

### Resolução

**Resolução:** em um multi-armed bandit, cada ação a tem valor estimado Q(a). Explotar é escolher argmax Q(a); explorar é escolher ações com mais incerteza para melhorar as estimativas (ex.: ε-greedy, UCB, Thompson sampling). A alternativa que separa corretamente os termos é a B.

---

## onia-q092 · Questão 73 · Eixo 6 · mc · 10 pts

Um cientista de dados está regularizando uma rede neural que está apresentando overfitting no conjunto de treinamento.

**a)** Explique a diferença entre regularização **L1** (Lasso) e **L2** (Ridge) em termos de como cada uma penaliza os pesos da rede. Qual das duas promove esparsidade (muitos pesos zerados)? (3 pts)

**b)** Explique o conceito de **dropout** como técnica de regularização: como ele funciona durante o treinamento e por que não é aplicado durante a inferência. (3 pts)

**c)** Outra técnica é o **early stopping**. Explique como ela funciona e qual é o critério para decidir quando parar o treinamento. (2 pts)

**d)** Se o dataset é muito pequeno (menos de 1000 amostras), qual das técnicas acima (L1, L2, dropout, early stopping) combinaria melhor com **data augmentation**? Justifique. (2 pts)

**Assinale a alternativa que sintetiza CORRETAMENTE as respostas dos itens acima.**

**Alternativas**

- **A)** L1 promove esparsidade porque o subgradiente da penalidade é λ·sinal(w), empurrando pesos exatamente para zero; L2 apenas encolhe proporcionalmente (gradiente 2λw). O dropout zera unidades aleatoriamente durante o treino (escala 1/(1−p)) e funciona como ensemble de sub-redes, sendo desativado na inferência para manter a predição determinística. O early stopping monitora a perda de validação e para quando ela deixa de melhorar (paciência), restaurando o melhor checkpoint. Com menos de 1000 amostras, o dropout combina melhor com data augmentation, pois atua no espaço de features enquanto a augmentação atua no espaço de entrada, regularizando um modelo de alta capacidade.
- **B)** L2 promove esparsidade porque zera pesos exatamente; L1 apenas encolhe proporcionalmente. O dropout mantém todas as unidades ativas no treino e zera algumas na inferência para reduzir variância. O early stopping para sempre no final do número fixo de épocas. Com poucas amostras, L1 é a melhor combinação com augmentation porque aumenta a capacidade do modelo.
- **C)** L1 e L2 são idênticas; nenhuma promove esparsidade. O dropout aplica-se também na inferência para estimar incerteza. O early stopping usa a perda de treino como critério. Com poucas amostras, early stopping não deve ser usado com augmentation.
- **D)** L1 promove esparsidade; L2 não. Dropout é uma forma de aumento de dados que duplica amostras no treino. Early stopping monitora a acurácia de treino. Com poucas amostras, L2 é a única técnica que combina com augmentation, pois dropout sempre causa underfitting.
- **E)** L1 e L2 encolhem pesos, mas só L2 zera; dropout remove ruído do dataset; early stopping aumenta a taxa de aprendizado. Com poucas amostras, nenhuma dessas técnicas deve ser combinada com augmentation porque dados sintéticos já regularizam suficientemente.

**Resposta:** A

### Resolução

**a)** L1 adiciona λΣ|w| à perda; o subgradiente λ·sinal(w) empurra cada peso para zero com força constante, zerando muitos deles → esparsidade. L2 adiciona λΣw², com gradiente 2λw: encolhe proporcionalmente ao valor, sem zerar exatamente. L1 promove esparsidade.

**b)** No dropout, durante o treino, cada unidade é zerada com probabilidade p, independentemente por exemplo; as restantes são reescaladas por 1/(1−p) (inverted dropout). Isso evita co-adaptação e aproxima um ensemble de sub-redes. Na inferência ele é desligado para a predição ser determinística (o reescalonamento já ocorreu no treino).

**c)** Early stopping monitora a perda de validação a cada época e para quando ela não melhora por "paciência" de épocas, restaurando os pesos do melhor checkpoint.

**d)** Com menos de 1000 amostras, o dropout complementa a data augmentation: a augmentação perturba a entrada e o dropout perturba as features internas, combatendo o overfitting de um modelo de alta capacidade; o early stopping entra como complemento barato de seleção de época.

Logo, a alternativa correta é a A.

---

## onia-q093 · Questão 47 · Eixo 5 · mc · 10 pts

Em um problema de classificação multiclasse com 10 classes, um modelo de rede neural apresenta as seguintes métricas no conjunto de teste: acurácia = 75%, F1-Score macro = 45%. Qual das seguintes explicações é MAIS provável para essa discrepância?

**Alternativas**

- **A)** O modelo está funcionando corretamente; acurácia e F1-Score macro devem ser sempre iguais em problemas multiclasse.
- **B)** O dataset está balanceado entre todas as 10 classes, e a discrepância é causada por erro de medição.
- **C)** O dataset está desbalanceado, com algumas classes tendo muitos mais exemplos que outras; a acurácia é inflada pelas classes majoritárias, enquanto o F1-Score macro dá peso igual a todas as classes, revelando o desempenho real em classes minoritárias.
- **D)** O modelo está em underfitting; ambos os valores deveriam ser menores que 50%.
- **E)** A discrepância é causada por data leakage, onde dados de teste foram incorretamente incluídos no treinamento.

**Resposta:** C

### Resolução

**Resolução:** exemplo numérico: 1000 exemplos de teste, 10 classes, sendo 900 da classe 1. Um modelo que sempre prevê a classe 1 obtém acurácia = 90%, mas F1 por classe: 0,947 para a classe 1 e 0 para as outras 9 → F1 macro ≈ 9,5%. Assim, acurácia alta com F1 macro baixo é a assinatura de desbalanceamento com desempenho ruim nas classes raras. Logo, a explicação mais provável é a C.

---

## onia-q094 · Questão 74 · Eixo 6 · mc · 10 pts

O otimizador Adam combina duas ideias principais de otimização.

**a)** Quais são os dois momentos (estimativas) que o Adam mantém para cada parâmetro? (2 pts)

**b)** O que cada momento estima e qual a sua sigla matemática (m e v)? (4 pts)

**c)** Explique a correção de viés (bias correction) no Adam: por que ela é necessária nos primeiros passos de treinamento? (4 pts)

**Assinale a alternativa que sintetiza CORRETAMENTE as respostas dos itens acima.**

**Alternativas**

- **A)** Adam mantém m (média móvel dos gradientes) e v (média móvel dos gradientes ao quadrado); m estima a direção do gradiente e v a escala/variância dele, de modo que a atualização usa m̂/(√v̂+ε); a correção de viés divide m e v por (1−β^t), pois ambos partem de zero e ficam subestimados nos primeiros passos.
- **B)** Adam mantém apenas a média dos gradientes; v é a taxa de aprendizado; a correção de viés é necessária porque o gradiente é ruidoso em qualquer passo.
- **C)** Adam mantém m e v, mas m é a média dos quadrados dos gradientes e v é a média dos gradientes; a correção de viés só é necessária no fim do treinamento.
- **D)** Adam mantém m e v; ambos são inicializados com a média do dataset, o que dispensa correção de viés; v é usado para aumentar o passo em parâmetros com gradientes grandes.
- **E)** Adam mantém m e v; a correção de viés multiplica m e v por (1−β^t) para reduzir o passo no início; v substitui a taxa de aprendizado.

**Resposta:** A

### Resolução

**a)** Adam mantém dois momentos: m (média móvel dos gradientes) e v (média móvel dos quadrados dos gradientes).

**b)** m_t = β₁m_{t−1} + (1−β₁)g_t estima a média/direção do gradiente; v_t = β₂v_{t−1} + (1−β₂)g_t² estima a variância/magnitude. A atualização é θ ← θ − η·m̂/(√v̂+ε): m orienta e v escala o passo por parâmetro.

**c)** Como m₀ = v₀ = 0, em um processo estacionário E[m_t] = (1−β₁^t)E[g], isto é, m_t subestima o gradiente por (1−β₁^t) (idem para v). A correção m̂ = m_t/(1−β₁^t) e v̂ = v_t/(1−β₂^t) remove esse viés; em t = 1, por exemplo, m̂ = g. Sem ela, os primeiros passos seriam minúsculos.

Logo, a alternativa correta é a A.

---

## onia-q095 · Questão 89 · Eixo 5 · mc · 10 pts

No algoritmo de árvore de decisão, o que a **entropia** mede em relação a um nó?

**Alternativas**

- **A)** A dispersão dos valores numéricos das features
- **B)** O grau de impureza (ou incerteza) dos rótulos dos exemplos naquele nó
- **C)** A profundidade máxima que a árvore pode atingir
- **D)** O número de exemplos/classificação corretos naquele nó
- **E)** A soma dos quadrados dos resíduos dos exemplos no nó

**Resposta:** B

### Resolução

**Resolução:** exemplo: nó com 7 exemplos da classe A e 3 da classe B → H = −0,7·log₂0,7 − 0,3·log₂0,3 ≈ 0,881 bits. Nó puro: H = 0. O ganho de informação de um split é H(pai) − Σ (n_i/n)·H(filho). Logo, entropia mede impureza/incerteza dos rótulos, o que corresponde à alternativa B.

---

## onia-q096 · Questão 51 · Eixo 6 · mc · 10 pts

Um pesquisador está treinando uma rede neural profunda para classificação de imagens e observa que o treinamento é extremamente lento, com o loss variando erraticamente entre épocas. O pesquisador usa SGD puro com taxa de aprendizado alta.

**a)** Explique por que o otimizador Adam frequentemente converge mais rápido que SGD puro no início do treinamento. Quais mecanismos do Adam contribuem para isso? (4 pts)

**b)** Explique o que são os momentos de primeira e segunda ordem no Adam e por que a correção de viés (bias correction) é necessária nos primeiros passos. (3 pts)

**c)** Em que cenários SGD com momentum pode ser preferível ao Adam? Cite pelo menos uma vantagem. (3 pts)

**Assinale a alternativa que sintetiza CORRETAMENTE as respostas dos itens acima.**

**Alternativas**

- **A)** Adam converge mais rápido no início porque adapta a taxa por parâmetro (dividindo pelo RMS dos gradientes) e usa o momentum de primeira ordem; m estima o gradiente médio e v o quadrado médio, e a correção de viés compensa a inicialização em zero de ambos; SGD com momentum pode ser preferível quando a generalização é o foco, pois tende a encontrar mínimos mais planos e tem menos hiperparâmetros sensíveis e menor custo de memória.
- **B)** Adam converge mais rápido porque usa a segunda derivada exata (Hessiana); m e v são a Hessiana e sua inversa; a correção de viés é desnecessária; SGD com momentum nunca é preferível.
- **C)** Adam converge mais devagar no início porque não usa momentum; m é a variância e v a média dos gradientes; a correção de viés aumenta a taxa de aprendizado nos primeiros passos; SGD com momentum é preferível apenas por ser mais lento.
- **D)** Adam e SGD com momentum são idênticos no início; m e v são hiperparâmetros fixos; a correção de viés é um detalhe estético; SGD com momentum é preferível quando se quer convergência mais rápida em todas as métricas.
- **E)** Adam converge mais rápido porque o learning rate é sempre maior que no SGD; m e v são a média e o desvio dos pesos; a correção de viés evita overfitting nos primeiros passos; SGD com momentum é preferível apenas em problemas convexos.

**Resposta:** A

### Resolução

**a)** Adam converge mais rápido no início por dois mecanismos: adaptatividade por parâmetro (divide o passo pelo RMS do gradiente, usando √v̂) e momentum de primeira ordem (m), que suaviza oscilações e acelera na direção consistente. Isso o torna mais robusto à escolha inicial da taxa de aprendizado que o SGD puro.

**b)** m_t = β₁m_{t−1} + (1−β₁)g_t é o primeiro momento (média dos gradientes: direção); v_t = β₂v_{t−1} + (1−β₂)g_t² é o segundo (média dos quadrados: magnitude/variância). Como ambos partem de zero, E[m_t] = (1−β₁^t)E[g] e a correção divide por (1−β^t), necessária nos primeiros passos para não subestimar as atualizações.

**c)** SGD com momentum pode ser preferível quando a generalização importa mais que a velocidade: em visão computacional ele tende a encontrar mínimos mais planos, tem menos hiperparâmetros sensíveis e menor overhead de memória.

Logo, a alternativa correta é a A.

---

## onia-q097 · Questão 41 · Eixo 5 · mc · 10 pts

Um pesquisador está construindo um classificador para diagnosticar uma doença rara. Ele treina uma SVM com kernel RBF e observa que o modelo classifica corretamente todos os exemplos de treinamento, mas falha em 40% dos casos de teste. Qual das seguintes afirmações descreve melhor a situação e a ação mais apropriada?

**Alternativas**

- **A)** O modelo está em underfitting; o pesquisador deve aumentar a complexidade do modelo adicionando mais features.
- **B)** O modelo está em overfitting; o pesquisador deve aplicar regularização (reduzir C no caso da SVM) ou usar um kernel mais simples para generalizar melhor.
- **C)** O problema é causado por dados desbalanceados; o pesquisador deve usar acurácia como métrica principal.
- **D)** O problema é causado por feature scaling inadequado; o pesquisador deve remover todas as features numéricas.
- **E)** O problema é causado por data leakage; o pesquisador deve adicionar mais dados de teste ao treinamento.

**Resposta:** B

### Resolução

**Resolução:** o gap de 40 pontos entre treino perfeito e teste ruim indica variância alta (overfitting). Na SVM com kernel RBF, C grande deixa a margem rígida e ajusta demais os pontos; C menor regulariza e suaviza a fronteira. Alternativas: kernel linear, ajustar γ, validar com cross-validation, coletar mais dados. Portanto, a alternativa correta é a B (com o ajuste de reduzir C, coerente com o efeito da regularização).

---

## onia-q098 · Questão 25 · Eixo 6 · mc · 10 pts

Durante o treinamento de uma rede neural profunda, o pesquisador observa que os valores de ativação nas camadas intermediárias mudam drasticamente a cada atualização de peso, tornando o treinamento instável e lento.

**a)** Qual técnica foi desenvolvida para resolver este problema? Explique seu mecanismo de ação (normalização de ativações + parâmetros aprendíveis). (3 pts)

**b)** Explique por que a Batch Normalization acelera o treinamento, relacionando com a ideia de "internal covariate shift". (3 pts)

**c)** Durante a inferência (predição com novos dados), a Batch Normalization usa a média e variância acumuladas do treinamento em vez das do batch atual. Explique por que isso é necessário e como essas estatísticas são armazenadas. (2 pts)

**d)** Cite uma limitação da Batch Normalization quando o batch size é muito pequeno e explique uma alternativa que resolve esse problema. (2 pts)

**Assinale a alternativa que sintetiza CORRETAMENTE as respostas dos itens acima.**

**Alternativas**

- **A)** Batch Normalization: normaliza cada ativação por mini-batch (x̂ = (x−μ_B)/√(σ_B²+ε)) e aplica uma transformação afim aprendível γx̂+β; acelera porque estabiliza as distribuições das entradas das camadas (internal covariate shift), permitindo taxas de aprendizado maiores; na inferência usa médias acumuladas porque a predição deve ser determinística e independente do batch; com batch pequeno as estatísticas ficam ruidosas, e Layer Normalization resolve por normalizar por exemplo.
- **B)** Dropout: desliga neurônios; acelera porque aumenta o número de parâmetros; na inferência usa as estatísticas do batch atual; com batch pequeno funciona melhor, e L1 resolve.
- **C)** Batch Normalization, mas ela normaliza os pesos e não as ativações; acelera porque reduz o número de parâmetros; na inferência usa as estatísticas do batch atual para maior precisão; com batch pequeno o problema é o excesso de memória, resolvido por gradient checkpointing.
- **D)** Early stopping: interrompe o treino; acelera porque evita overfitting; na inferência congela os últimos pesos; com batch pequeno o problema é a variância dos pesos, resolvida por momentum.
- **E)** Weight decay: penaliza pesos grandes; acelera porque zera os gradientes; na inferência usa a média dos pesos; com batch pequeno é preferível à BN, pois não depende do batch.

**Resposta:** A

### Resolução

**a)** Batch Normalization. Para cada feature de um mini-batch: μ_B (média) e σ_B² (variância); x̂ = (x−μ_B)/√(σ_B²+ε); y = γx̂ + β, com γ e β aprendíveis.

**b)** Ao estabilizar a distribuição das entradas de cada camada (internal covariate shift), permite taxas de aprendizado maiores e menor sensibilidade à inicialização; trabalhos posteriores mostram que parte do ganho vem de suavizar o landscape da perda.

**c)** Na inferência o resultado não pode depender dos outros exemplos do batch; usam-se médias acumuladas (running_mean/running_var, atualizadas com momentum durante o treino) guardadas como buffers, junto de γ e β.

**d)** Com batch pequeno, μ_B e σ_B² ficam ruidosos e degradam o desempenho; a Layer Normalization normaliza por exemplo, independentemente do batch (GroupNorm e InstanceNorm também são alternativas).

Logo, a alternativa correta é a A.

---

## onia-q099 · Questão 18 · Eixo 6 · mc · 10 pts

O BERT (Bidirectional Encoder Representations from Transformers) é amplamente usado para tarefas de NLP. Considere as seguintes afirmações sobre o token [CLS] no BERT:

**a)** Qual é a função principal do token [CLS] no BERT? (3 pts)

**b)** O hidden state associado ao token [CLS] é utilizado como representação de qual tipo de tarefa? (2 pts)

**c)** Por que o BERT utiliza [CLS] em vez de usar a média de todos os tokens da sequência como representação? (3 pts)

**d)** Em tarefas de NER (Named Entity Recognition), o token [CLS] é utilizado para a classificação de cada token? Justifique. (2 pts)

**Assinale a alternativa que sintetiza CORRETAMENTE as respostas dos itens acima.**

**Alternativas**

- **A)** O [CLS] é um token especial no início da sequência cujo hidden state final agrega o contexto via self-attention, servindo de representação para tarefas de classificação de nível de sequência (ex.: sentimento, tópico, spam); ele é preferido à média porque é aprendido para resumir a sequência e pode ponderar tokens relevantes, enquanto a média dilui informação em palavras funcionais e varia com o comprimento; em NER não se usa [CLS] para classificar cada token — usam-se os hidden states de cada token.
- **B)** O [CLS] é um token especial no fim da sequência; seu hidden state é usado para tarefas token-level (ex.: NER); ele é preferido à média porque tem dimensão maior; em NER, [CLS] classifica cada token.
- **C)** O [CLS] serve apenas para separar frases; seu hidden state é descartado na classificação; a média dos tokens é sempre melhor; em NER usa-se [CLS] para cada token.
- **D)** O [CLS] é a média dos embeddings dos tokens; é usado para tarefas de tradução sequência-a-sequência; não há diferença entre [CLS] e média; em NER [CLS] representa a entidade.
- **E)** O [CLS] é um token especial cujo hidden state representa a sequência; é usado apenas em tarefas de geração autoregressiva; ele é preferido à média porque não depende do treinamento; em NER, [CLS] e os tokens são equivalentes.

**Resposta:** A

### Resolução

**a)** O [CLS] é um token especial inserido no início; via self-attention seu hidden state final agrega informação de toda a sequência.

**b)** Serve a tarefas de classificação de nível de sequência: sentimento, tópico, spam, paráfrase.

**c)** Ele é aprendido (inclusive no pré-treinamento) para resumir a sequência e pode ponderar tokens relevantes; a média dilui palavras funcionais e depende do comprimento.

**d)** Não: em NER cada hidden state de token é classificado individualmente (Pessoa, Local, O...); o [CLS] não representa cada token.

Logo, a alternativa correta é a A.

---

## onia-q100 · Questão 01 · Eixo 5 · mc · 10 pts

Um pesquisador treina um modelo de classificação para prever se um paciente terá complicações após uma cirurgia. Ele inclui como feature o "resultado da biópsia pós-operatória", que só fica disponível dias após a cirurgia. O modelo obtém acurácia de 98% no conjunto de teste. Qual problema está presente nos dados?

**Alternativas**

- **A)** Underfitting, pois o modelo é simples demais para capturar os padrões dos dados.
- **B)** Data leakage (vazamento de dados), pois uma feature que não estaria disponível no momento da predição está sendo usada no treinamento.
- **C)** Overfitting, pois o modelo memorizou os dados de treinamento.
- **D)** Collinearity, pois as features estão altamente correlacionadas entre si.
- **E)** Label noise, pois os rótulos de classe estão incorretos no conjunto de dados.

**Resposta:** B

### Resolução

**Resolução:** regra básica: toda feature usada no treino deve estar disponível no momento da inferência. O resultado da biópsia pós-operatória é posterior à cirurgia, então há vazamento temporal (data leakage). Detecção: checar disponibilidade temporal de cada feature, fazer ablação removendo-a e comparar com o baseline. Correção: removê-la do modelo pré-operatório (ou usá-la apenas em um modelo pós-operatório). Logo, a alternativa correta é a B.

---
