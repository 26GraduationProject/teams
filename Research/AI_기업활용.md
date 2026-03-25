# 🏢 글로벌 주요 기업의 고객 세그멘테이션 AI 아키텍처 분석

최신 글로벌 CRM, 소셜 미디어 플랫폼, 이커머스 및 엔터테인먼트 기업들은 고객 세분화(Segmentation)를 위해 단순한 통계적 분류를 넘어, 트랜스포머(Transformer)와 그래프 신경망(GNN) 기반의 고도화된 AI 아키텍처를 채택하고 있습니다. 본 문서는 각 기업의 핵심 입력 피쳐, 임베딩 방식, 알고리즘 및 신경망 모델 구조를 분석합니다.


## 기업별 상세 기술 구조 (Deep Dive)

### 1 Salesforce (세일즈포스)
세일즈포스는 B2B 및 B2C의 복합적인 과업을 처리하기 위해 예측형 AI와 생성형 AI를 결합한 하이브리드 구조를 사용합니다.

* **핵심 모델 (Neural Network):** 다양한 예측(구매, 이탈 등)을 동시에 수행하는 **Multi-task Learning (MTL)** 신경망 및 자체 트랜스포머 기반 LLM (**XGen, xLAM**). 외부 모델을 데이터 이동 없이 연결하는 Zero-copy 아키텍처가 특징입니다.
* **알고리즘 (Algorithm):** 전통적 정형 데이터 분류용 **XGBoost**와 비정형 데이터 검색용 **Vector Search(Milvus)** 알고리즘 혼용.
* **임베딩 (Embedding):** 상담 로그 등의 텍스트를 고차원 벡터로 변환하는 **Sentence-BERT(SBERT)**와 범주형 데이터를 압축하는 **Entity Embedding**.
* **입력 피쳐 (Features):** 고객의 정형 거래 데이터(RFM)와 이메일, 상담 기록 등의 비정형 텍스트.

### 2 Meta (메타)
메타는 초대규모의 실시간 스트리밍 데이터를 처리하며, 사용자의 콘텐츠 소비 '순서'를 바탕으로 자율적인 타겟팅을 수행합니다.

* **핵심 모델 (Neural Network):** **Lattice** (거대 파운데이션 신경망) 및 **Andromeda** (실시간 스트리밍 처리 모델). 과거 LSTM에서 **Transformer**와 **DLRM** 구조로 완전 전환했습니다.
* **알고리즘 (Algorithm):** **Sequence Learning** (순차 학습) 및 모바일 디바이스 서빙을 위한 **Knowledge Distillation** (지식 증류).
* **임베딩 (Embedding):** 길이가 제각각인 행동 시퀀스를 처리하는 **Jagged Tensor** 방식과 이미지/텍스트를 결합하는 **Multimodal Embedding**.
* **입력 피쳐 (Features):** 초단위 체류 시간(Dwell time), 스크롤 속도, 광고 이미지 픽셀 및 카피 텍스트.

### 3 X (구 트위터)
X는 텍스트와 관계망 중심의 특성을 살려, 그래프 기반의 아키텍처를 통해 미세한 관심사 군집을 실시간으로 도출합니다.

* **핵심 모델 (Neural Network):** 15억 개 이상의 노드를 처리하는 거대 그래프 신경망인 **TwHIN** (Twitter Heterogeneous Information Network).
* **알고리즘 (Algorithm):** Metis 알고리즘 기반의 **SimClusters** (커뮤니티 탐지 및 군집화).
* **임베딩 (Embedding):** 사용자, 트윗, 미디어를 하나의 벡터 공간에 배치하는 **Graph Node Embedding**.
* **입력 피쳐 (Features):** 팔로우/팔로워 그래프, 리트윗 체인, 해시태그 및 실시간 대화 내용.

### 4 Adobe (어도비)
어도비 Experience Platform(AEP)은 사용자가 디지털 접점에 머무는 찰나의 순간에 세그먼트를 결정짓는 엣지(Edge) 컴퓨팅에 특화되어 있습니다.

* **핵심 모델 (Neural Network):** **DeepFM (Deep Factorization Machines)** 및 **GBDT**. 고차원과 저차원의 특징 상호작용을 동시에 학습합니다.
* **알고리즘 (Algorithm):** 특정 행동을 할 확률을 0~100점으로 실시간 산출하는 **Propensity Scoring** (성향 점수화).
* **임베딩 (Embedding):** 위치, 시간 등 다양한 컨텍스트 범주를 밀집 벡터로 변환하여 상호작용을 계산하는 **Feature Interaction Embedding**.
* **입력 피쳐 (Features):** 실시간 접속 위치(IP), 디바이스 환경, 실시간 페이지 이동 경로(Sequence).

### 5 HubSpot (허브스팟)
허브스팟은 중소/중견 기업을 위해 고도화된 ML 모델보다는 사용성이 뛰어난 LLM 에이전트 오케스트레이션에 집중합니다.

* **핵심 모델 (Neural Network):** **Agentic Workflow** 기반의 경량화된 LLM 시스템 (Breeze Intelligence).
* **알고리즘 (Algorithm):** **RAG (Retrieval-Augmented Generation)** 및 자율적인 데이터 수집(Autonomous Retrieval).
* **임베딩 (Embedding):** 텍스트 기반의 **Semantic Vector Embedding**.
* **입력 피쳐 (Features):** 내부 CRM 텍스트 데이터 및 Clearbit 등을 통해 실시간으로 보강(Enrichment)되는 외부 기업 정보.

### 6 Amazon (아마존)
아마존은 '세그먼트'를 넓은 그룹이 아닌 '개인(Segment of One)'으로 쪼개며, 사용자의 현재 '세션(Session)' 내에서의 의도를 실시간으로 파악하는 데 특화되어 있습니다.

* **핵심 모델 (Neural Network):** **NCF (Neural Collaborative Filtering)** 및 시계열 기반의 **Transformer / HRNN** (Hierarchical RNN).
* **알고리즘 (Algorithm):** 전통적인 **Item-to-Item Collaborative Filtering**을 딥러닝으로 고도화하여, 특정 상품을 본 고객들을 실시간 구매 의도별 세그먼트로 묶어냅니다.
* **임베딩 (Embedding):** **Sequence Embedding** (사용자가 클릭한 상품들의 순서를 벡터화) 및 **Item Embedding** (상품의 메타데이터를 벡터화).
* **입력 피쳐 (Features):** 실시간 검색 쿼리, 장바구니 담기/빼기, 특정 카테고리 페이지 체류 시간, 과거 결제 이력.

### 7 Spotify (스포티파이)
스포티파이는 사용자의 음악적 취향뿐만 아니라 현재의 '기분(Mood)'과 '상황(Context)'이라는 고도의 감성적 세그먼트를 AI로 분리해 냅니다.

* **핵심 모델 (Neural Network):** 추천과 탐색의 균형을 맞추는 **BaRT (Bandits for Recommendations as Treatments)** 아키텍처 및 **Two-Tower Neural Network**.
* **알고리즘 (Algorithm):** **ANN (Approximate Nearest Neighbors)**을 활용해 취향 벡터가 유사한 유저/음원 세그먼트를 빠르게 탐색하고, **Multi-Armed Bandit (강화학습)**으로 새로운 음악에 대한 사용자 세그먼트의 반응을 테스트합니다.
* **임베딩 (Embedding):** 음원의 파형을 분석하는 **CNN 기반 Audio Spectrogram Embedding**과 플레이리스트의 맥락을 분석하는 **Word2Vec (NLP)** 임베딩을 결합.
* **입력 피쳐 (Features):** 스킵(Skip) 버튼 누르는 타이밍, 반복 청취 여부, 시간대, 음원 자체의 어쿠스틱 특성(BPM, 댄서빌리티, 어쿠스틱스).

### 8 TikTok (틱톡 - ByteDance)
틱톡은 팔로워 네트워크(소셜 그래프)보다 콘텐츠 자체에 대한 반응(관심사 그래프)을 기반으로 수만 개의 '서브컬처 세그먼트'를 실시간으로 만들어냅니다.

* **핵심 모델 (Neural Network):** 실시간 파라미터 업데이트가 가능한 초대규모 추천 시스템인 **Monolith**.
* **알고리즘 (Algorithm):** **Deep CTR (Click-Through Rate) Prediction**. 사용자가 다음 영상을 끝까지 볼지, 넘길지 확률을 계산하여 즉각적으로 관심사 세그먼트를 이동시킵니다.
* **임베딩 (Embedding):** 모델의 충돌 없이 희소 데이터(Sparse Data)를 무한대에 가깝게 처리할 수 있는 **Collisionless Sparse Embedding** 및 영상의 시각/청각적 요소를 추출하는 **Multimodal Embedding**.
* **입력 피쳐 (Features):** 마이크로 인터랙션(영상 완독률, 화면 터치, 공유 버튼 클릭), 크리에이터 연결망, 영상 내 객체 및 오디오 태그.