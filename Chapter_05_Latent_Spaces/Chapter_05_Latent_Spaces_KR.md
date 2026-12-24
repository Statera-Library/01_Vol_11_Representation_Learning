**Volume 11. Representation Learning**

# 05. Latent Spaces

## 05.00 What is Latent Space

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

잠재 공간(Latent Space)은 복잡한 데이터를 원래의 관측 가능한 특징(Observable Features)이 아닌 학습된 내부 변수(Internal Variables)를 통해 표현하는 추상적인 수학적 공간이다. 인공지능(Artificial Intelligence) 모델은 원시 정보(Raw Information)를 직접 처리하는 대신, 내재된 패턴(Pattern), 관계(Relationship), 의미 있는 특성(Characteristic)을 포착하는 표현으로 입력을 변환한다. 이러한 표현은 학습(Learning), 추론(Reasoning), 예측(Prediction), 생성(Generation)의 기반을 제공한다.

잠재(Latent)라는 용어는 숨겨져 있거나 직접 관측할 수 없는 정보를 의미한다. 예를 들어, 디지털 이미지(Digital Image)는 수천 또는 수백만 개의 픽셀 값(Pixel Value)으로 구성되지만, 의미 있는 특성에는 객체의 정체성(Object Identity), 형태(Shape), 방향(Orientation), 질감(Texture), 조명 조건(Lighting Condition) 등이 포함될 수 있다. 잠재 공간은 이러한 내재적 특성을 학습 알고리즘(Learning Algorithm)이 효율적으로 처리할 수 있는 수치적 좌표(Numerical Coordinates)로 표현하고자 한다.

수학적 관점에서 잠재 공간은 일반적으로 다차원 벡터 공간(Multidimensional Vector Space)으로 표현된다. 각각의 입력 샘플(Input Sample)은 학습 과정에서 획득한 변환(Transformation)을 통해 잠재 벡터(Latent Vector)로 매핑된다. 개별 차원(Dimension)은 원본 데이터에 관한 정보를 집합적으로 인코딩한다. 모델 아키텍처(Model Architecture)와 학습 목적(Learning Objective)에 따라 잠재 표현(Latent Representation)은 입력보다 낮은 차원을 가지거나 더욱 풍부한 내부 구조를 가질 수 있다.

잠재 공간 학습(Latent Space Learning)의 근본적인 목적은 단순한 차원 축소(Dimensionality Reduction)가 아니라 유용한 표현(Useful Representation)을 발견하는 것이다. 전통적인 차원 축소 기법은 주로 통계적 변동(Statistical Variation)이나 기하학적 관계(Geometric Relationship)를 보존하는 데 중점을 둔다. 신경망 기반 표현 학습(Neural Representation Learning)은 수작업으로 설계된 특징(Handcrafted Features)으로 표현하기 어려운 비선형 의존성(Nonlinear Dependency), 계층적 구조(Hierarchical Structure), 의미적 관계(Semantic Relationship)까지 포착할 수 있다.

인코더(Encoder)는 관측 가능한 데이터를 잠재 표현으로 변환하는 대표적인 메커니즘이다. 인코더는 입력을 받아 여러 계산 계층(Computational Layer)을 통해 관련 정보를 점진적으로 추출한다. 생성된 잠재 벡터는 이후 분류기(Classifier), 예측기(Predictor), 디코더(Decoder), 의사결정 모듈(Decision-Making Module) 등에 의해 처리될 수 있다. 오토인코더(Autoencoder)에서는 디코더가 잠재 표현 내부에 보존된 정보를 활용하여 원래의 입력을 재구성(Reconstruction)한다.

잠재 공간의 차원 수(Dimensionality)는 표현 능력(Expressive Capacity)과 계산 효율성(Computational Efficiency)에 영향을 미친다. 상대적으로 작은 잠재 공간은 정보 압축(Information Compression)을 유도하고 불필요한 중복성(Redundancy)을 감소시킬 수 있다. 그러나 과도한 압축은 중요한 세부 정보를 제거할 수 있다. 더 큰 잠재 공간은 복잡한 정보를 보존할 수 있지만, 중복 특징(Redundant Features)을 발생시키고 계산 비용(Computational Cost)을 증가시키며 해석을 어렵게 만들 수 있다.

잘 구성된 잠재 공간은 일반적으로 의미 있는 기하학적 관계(Geometric Relationship)를 나타낸다. 유사한 의미적 특성(Semantic Characteristics)을 공유하는 샘플은 서로 인접한 영역에 위치할 수 있으며, 상당히 다른 샘플은 서로 멀리 떨어진 영역에 위치할 수 있다. 이러한 구조는 유사도 측정(Similarity Measurement), 군집화(Clustering), 정보 검색(Information Retrieval), 분류(Classification)를 가능하게 한다. 그러나 의미 있는 근접성(Proximity)이 항상 보장되는 것은 아니며, 학습 목적과 거리 척도(Distance Metric)에 크게 의존한다.

잠재 공간은 다양체 가설(Manifold Hypothesis)과 밀접하게 관련되어 있다. 다양체 가설은 다양한 형태의 고차원 실제 데이터(High-Dimensional Real-World Data)가 실질적으로 더 낮은 내재적 차원(Intrinsic Dimensionality)을 가진 구조 주변에 집중되어 있다고 설명한다. 이미지가 수백만 개의 수치 값으로 구성되어 있더라도 이미지의 외형을 결정하는 요인의 수는 훨씬 적을 수 있다. 표현 학습(Representation Learning)은 이러한 내재적 구조(Underlying Structure)를 발견하고 활용하고자 한다.

잠재 변수(Latent Variable)는 데이터의 관측 가능한 속성을 형성하는 숨겨진 요인(Hidden Factor)을 나타낸다. 얼굴 이미지(Facial Image)의 경우 이러한 요인에는 표정(Expression), 방향(Orientation), 정체성(Identity), 조명(Illumination) 등이 포함될 수 있다. 그러나 학습된 잠재 변수가 반드시 인간이 인식할 수 있는 개념과 직접적으로 대응하는 것은 아니다. 개별 차원은 여러 특성의 조합을 인코딩하는 경우가 많으며, 이러한 정보는 전체 표현에 걸쳐 분산되어 존재한다.

분리된 표현 학습(Disentangled Representation Learning)은 서로 다른 내재적 요인을 더욱 독립적으로 제어하거나 해석할 수 있도록 잠재 정보를 구성하는 것을 목표로 한다. 이상적인 경우 하나의 잠재 변수를 변경하면 관련 없는 속성에 큰 영향을 미치지 않으면서 특정 특성만 변화시킬 수 있다. 이러한 분리(Disentanglement)를 달성하기 위해서는 일반적으로 적절한 학습 목적, 아키텍처 가정(Architectural Assumption), 지도 학습 정보(Supervision), 추가적인 구조적 제약(Structural Constraint)이 필요하다.

연속성(Continuity)은 특히 생성 모델링(Generative Modeling)에서 중요한 잠재 공간의 속성이다. 서로 인접한 잠재 벡터가 유사한 출력에 대응할 경우, 좌표 사이를 점진적으로 이동하면서 생성된 샘플 간의 부드러운 전환(Smooth Transition)을 만들어 낼 수 있다. 이러한 과정을 잠재 공간 보간(Latent Space Interpolation)이라고 한다. 보간의 효과는 중간 좌표(Intermediate Coordinates)가 학습된 표현의 의미 있는 영역 내부에 유지되는지에 따라 달라진다.

잠재 공간 산술(Latent Arithmetic)은 벡터 연산(Vector Operation)을 통해 표현을 조작함으로써 이러한 기하학적 관점을 확장한다. 적절한 조건에서 잠재 벡터 간의 차이는 의미적 특성(Semantic Characteristics)의 변화를 근사할 수 있다. 이러한 방향 벡터(Direction Vector)를 더하거나 빼면 다른 속성을 유지하면서 특정 속성을 변경할 수 있다. 그러나 의미적 관계가 항상 선형적(Linear)인 것은 아니므로 이러한 연산에는 실증적 검증(Empirical Validation)이 필요하다.

생성 모델(Generative Model)은 잠재 공간을 활용하여 데이터의 가능한 구성(Configuration)을 표현하고 새로운 샘플을 생성한다. 변분 오토인코더(Variational Autoencoder, VAE)는 확률적 잠재 변수(Probabilistic Latent Variable)를 도입하며, 생성적 적대 신경망(Generative Adversarial Network, GAN)은 일반적으로 샘플링된 잠재 벡터를 합성 출력(Synthetic Output)으로 변환한다. 잠재 확산 모델(Latent Diffusion Model)은 학습된 표현 공간에서 잡음 제거(Denoising)를 수행하여 픽셀 공간(Pixel Space)을 직접 처리하는 방식보다 계산 요구량을 줄일 수 있다.

잠재 공간 시각화(Latent Space Visualization)는 연구자가 학습된 표현의 내부 구조(Internal Structure)를 조사할 수 있도록 지원한다. 주성분 분석(Principal Component Analysis, PCA), t-SNE(t-distributed Stochastic Neighbor Embedding), UMAP(Uniform Manifold Approximation and Projection)과 같은 기법은 고차원 벡터를 분석하기 위해 저차원 공간(Low-Dimensional Space)으로 투영한다. 이러한 투영(Projection)은 군집(Cluster), 중첩된 범주(Overlapping Categories), 비정상 샘플(Unusual Samples), 구조적 패턴(Structural Pattern)을 드러낼 수 있지만, 원래의 거리와 관계를 왜곡할 수도 있다.

대규모 언어 모델(Large Language Model, LLM) 역시 연속적인 트랜스포머 계층(Transformer Layer)을 통해 고차원 내부 표현 공간(Internal Representation Space)을 구성한다. 이러한 표현은 문맥 정보(Contextual Information), 언어적 관계(Linguistic Relationship), 후속 토큰(Subsequent Token) 예측과 관련된 특징을 인코딩한다. 전통적인 오토인코더의 병목 구조(Bottleneck Structure)와 달리, 언어 모델의 표현은 일반적으로 토큰 위치(Token Position), 어텐션 메커니즘(Attention Mechanism), 여러 계산 계층에 걸쳐 분산되어 있다.

로보틱스(Robotics)와 체화 인공지능(Embodied AI)에서 잠재 공간은 카메라(Camera), 라이다(LiDAR), 고유수용감각 센서(Proprioceptive Sensor), 기타 관측 시스템(Observation System)의 정보를 통합할 수 있다. 학습된 표현은 환경 이해(Environmental Understanding), 상태 추정(State Estimation), 움직임 예측(Motion Prediction), 제어(Control)를 지원할 수 있다. 이러한 표현의 실질적 가치는 공간적 관계(Spatial Relationship), 시간적 동역학(Temporal Dynamics), 환경적 불확실성(Environmental Uncertainty)을 포함한 작업 관련 물리적 정보를 얼마나 잘 보존하는지에 따라 결정된다.

잠재 공간의 품질(Quality)은 궁극적으로 해당 공간의 사용 목적에 따라 평가되어야 한다. 재구성 정확도(Reconstruction Accuracy), 의미적 일관성(Semantic Consistency), 표현 강건성(Representation Robustness), 후속 작업 성능(Downstream Task Performance), 일반화(Generalization)는 상호 보완적인 평가 관점(Evaluation Perspective)을 제공한다. 따라서 유용한 잠재 공간은 단순히 압축된 수치적 설명이 아니라 효과적인 학습과 지능적 행동(Intelligent Behavior)을 지원하는 구조화된 계산적 표현(Structured Computational Representation)이다.

## 05.01 Latent Variables

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

잠재 변수(Latent Variable)는 관측 가능한 데이터(Observable Data)에서 발견되는 특성과 관계를 형성하는 내재적 요인(Underlying Factor)을 나타내는 숨겨져 있거나 관측되지 않은 수량이다. 직접 측정되는 변수와 달리 잠재 변수는 통계적 분석(Statistical Analysis), 수학적 모델링(Mathematical Modeling), 기계 학습(Machine Learning)을 통해 추론되어야 한다. 잠재 변수는 의미 있는 정보를 포착하는 내부 표현(Internal Representation)을 통해 복잡한 관측 결과를 설명하는 메커니즘을 제공한다.

관측 변수(Observed Variable)와 잠재 변수의 구분은 표현 학습(Representation Learning)의 근본적인 개념이다. 관측 변수에는 이미지 픽셀(Image Pixel), 오디오 신호(Audio Signal), 온도 측정값(Temperature Reading), 텍스트 토큰(Textual Token)과 같이 측정 가능한 수량이 포함된다. 잠재 변수는 객체의 정체성(Object Identity), 감정 상태(Emotional State), 환경 조건(Environmental Condition), 의미적 정보(Semantic Meaning)와 같이 이러한 관측에 영향을 미치지만 원본 측정 데이터에서 직접 확인할 수 없는 내재적 속성을 설명한다.

서로 다른 관점에서 관측된 3차원 객체(Three-Dimensional Object)를 포함하는 이미지를 고려해 보자. 각각의 이미지는 관측 가능한 픽셀 값(Pixel Value)으로 구성되지만, 이미지의 외형은 객체의 기하학적 구조(Object Geometry), 카메라 위치(Camera Position), 조명(Illumination), 재질 특성(Material Property)과 같은 내재적 요인에 의존한다. 이러한 요인은 그 값이 반드시 명시적으로 제공되는 것이 아니며, 이용 가능한 관측 정보로부터 추정되어야 하므로 잠재 변수로 취급할 수 있다.

수학적 모델링(Mathematical Modeling)에서 관측 데이터는 일반적으로 x로 표시하며, 잠재 변수는 z로 표현한다. 확률적 잠재 변수 모델(Probabilistic Latent Variable Model)은 조건부 확률 분포(Conditional Probability Distribution) p(x\|z)를 통해 관측 가능한 데이터가 숨겨진 변수에 어떻게 의존하는지를 설명한다. 사전 확률 분포(Prior Distribution) p(z)를 도입함으로써 모델은 결합 확률 분포(Joint Probability Distribution) p(x,z)를 정의하며, 숨겨진 요인과 관측 가능한 결과 사이의 관계를 설명하는 수학적 기반을 제공한다.

관측 데이터의 주변 확률 분포(Marginal Probability Distribution)는 가능한 잠재 변수 값에 대해 적분(Integration)하거나 합산(Summation)함으로써 얻어진다. 이러한 정식화(Formulation)를 통해 모델은 유사한 관측 결과를 생성할 수 있는 여러 잠재적 구성(Hidden Configuration)을 고려할 수 있다. 확률적 모델링(Probabilistic Modeling)은 모든 관측에 고유한 내재적 설명이 존재한다고 가정하는 대신, 데이터 생성 과정(Data Generation Process)의 모호성(Ambiguity), 불완전한 정보(Incomplete Information), 불확실성(Uncertainty)을 명시적으로 수용한다.

잠재 변수 추론(Latent Variable Inference)은 관측된 정보로부터 숨겨진 변수를 추정하는 과정이다. 관측값 x가 주어졌을 때, 사후 확률 분포(Posterior Distribution) p(z\|x)는 서로 다른 잠재적 구성의 확률을 설명한다. 관측 변수와 잠재 변수 사이의 관계가 비선형적(Nonlinear)이거나 고차원적(High-Dimensional)인 경우 이러한 분포를 계산하는 것은 계산적으로 어려워질 수 있다. 따라서 현대 기계 학습에서는 근사 추론(Approximate Inference) 기법이 널리 활용된다.

고전적 통계 학습(Classical Statistical Learning)은 잠재 변수 모델의 여러 중요한 사례를 제공한다. 요인 분석(Factor Analysis)은 상대적으로 적은 수의 숨겨진 요인을 통해 관측 변수 간의 상관관계(Correlation)를 설명한다. 가우시안 혼합 모델(Gaussian Mixture Model, GMM)은 구성 요소의 소속 여부(Component Membership)를 나타내는 잠재 범주형 변수(Latent Categorical Variable)를 도입한다. 은닉 마르코프 모델(Hidden Markov Model, HMM)은 내재적 과정을 직접 측정할 수 없는 순차적 관측(Sequential Observation)을 설명하기 위해 잠재 상태(Latent State)를 활용한다.

기댓값 최대화 알고리즘(Expectation-Maximization Algorithm, EM)은 잠재 변수를 포함하는 확률적 모델의 매개변수(Parameter)를 추정하는 고전적인 접근 방식이다. 기댓값 단계(Expectation Step)는 현재 모델에서 숨겨진 변수와 관련된 충분 통계 정보(Sufficient Statistical Information)의 기댓값을 추정한다. 최대화 단계(Maximization Step)는 완전 데이터 로그 가능도(Complete-Data Log-Likelihood)의 기댓값을 향상시키도록 모델의 매개변수를 갱신한다. 이러한 과정의 반복적 수행은 점진적으로 개선된 매개변수 추정값을 생성할 수 있다.

신경망 기반 표현 학습(Neural Representation Learning)에서 잠재 변수는 원시 입력(Raw Input)을 내부 수치 표현(Internal Numerical Representation)으로 변환하는 인코더 네트워크(Encoder Network)를 통해 구성되는 경우가 많다. 사전에 정의된 통계적 관계를 부과할 수 있는 고전적 모델과 달리, 심층 신경망(Deep Neural Network)은 복잡한 비선형 변환(Nonlinear Transformation)을 학습할 수 있다. 이러한 유연성(Flexibility)은 잠재 표현이 다양한 데이터 양식(Data Modality)에 걸쳐 계층적 패턴(Hierarchical Pattern), 의미적 정보(Semantic Information), 의존성(Dependency)을 포착할 수 있도록 한다.

오토인코더(Autoencoder)는 신경망을 통해 잠재 표현을 학습하는 대표적인 사례를 제공한다. 인코더(Encoder)는 입력을 잠재 벡터(Latent Vector)로 매핑하고, 디코더(Decoder)는 원래의 관측 데이터를 재구성하고자 한다. 재구성 목적 함수(Reconstruction Objective)는 잠재 표현이 유용한 정보를 보존하도록 유도한다. 아키텍처 제약(Architectural Constraint), 정규화(Regularization), 병목 차원(Bottleneck Dimension)은 어떤 특성이 유지되고 어떤 정보가 제거되는지에 영향을 미친다.

변분 오토인코더(Variational Autoencoder, VAE)는 확률적 잠재 변수(Probabilistic Latent Variable)를 도입함으로써 결정론적 잠재 표현(Deterministic Latent Representation)을 확장한다. 인코더는 각각의 입력을 하나의 고정된 벡터에 할당하는 대신 근사 사후 확률 분포(Approximate Posterior Distribution)의 매개변수를 추정한다. 이후 잠재 샘플(Latent Sample)은 디코더로 전달된다. 학습 과정에서는 재구성 품질(Reconstruction Quality)과 분포 정규화(Distributional Regularization) 사이의 균형을 유지하여 확률적 추론(Probabilistic Inference)과 생성(Generation)을 지원하는 잠재 공간(Latent Space)을 형성하도록 유도한다.

잠재 변수는 연속형(Continuous), 이산형(Discrete), 또는 여러 변수 유형의 조합으로 구성될 수 있다. 연속형 변수(Continuous Variable)는 위치(Position), 방향(Orientation), 강도(Intensity)와 같이 부드럽게 변화하는 특성을 표현하는 데 적합하다. 이산형 변수(Discrete Variable)는 범주(Category), 작동 모드(Operating Mode), 기호적 상태(Symbolic State)를 나타낼 수 있다. 혼합형 잠재 변수 모델(Hybrid Latent Variable Model)은 이러한 형태를 결합하여 연속적인 물리적 속성과 이산적인 구조적 관계를 모두 포함하는 시스템을 설명한다.

잠재 변수 학습(Latent Variable Learning)의 중요한 과제 중 하나는 식별 가능성(Identifiability)이다. 이는 관측 가능한 데이터로부터 내재적 요인을 고유하게 복원할 수 있는지에 관한 문제이다. 서로 다른 잠재적 구성이나 변환이 동일한 관측 결과를 동등하게 설명할 수 있다. 따라서 추가적인 가정(Assumption)이나 제약 조건(Constraint)이 없다면 성공적인 재구성이나 예측이 학습된 변수가 실제 물리적 요인(Physical Factor) 또는 의미적 요인(Semantic Factor)에 대응한다는 것을 보장하지 않는다.

분리된 표현 학습(Disentangled Representation Learning)은 개별 변수 또는 변수 그룹이 서로 구별되는 특성을 포착하도록 잠재 요인(Latent Factor) 사이의 의존성을 감소시키고자 한다. 예를 들어, 생성 모델(Generative Model)은 객체의 정체성을 방향 및 조명과 분리하고자 할 수 있다. 이러한 구조적 구성은 제어 가능성(Controllability)과 해석 가능성(Interpretability)을 향상시킬 수 있다. 그러나 통계적 독립성(Statistical Independence)만으로 의미 있는 의미적 분리(Semantic Separation)나 인과적 분리(Causal Separation)가 보장되는 것은 아니다.

잠재 변수는 순차적 모델링(Sequential Modeling)과 자율 시스템(Autonomous System)에서도 중요하다. 로봇은 숨겨진 장애물(Hidden Obstacle), 객체의 의도(Object Intention), 불확실한 물리적 조건(Uncertain Physical Condition)을 포함하여 환경의 모든 속성을 직접 관측할 수 없다. 잠재 상태 표현(Latent State Representation)은 과거 관측 정보(Historical Observation)와 센서 측정값(Sensor Measurement)을 요약하여 부분 관측 가능성(Partial Observability) 환경에서 상태 추정(State Estimation), 미래 예측(Future Prediction), 경로 및 동작 계획(Motion Planning), 의사결정(Decision-Making)을 지원할 수 있다.

잠재 변수를 평가하기 위해서는 재구성 정확도(Reconstruction Accuracy)나 통계적 적합도(Statistical Fit)를 분석하는 것 이상의 접근이 필요하다. 잠재 변수의 유용성은 정보 보존(Information Preservation), 의미적 일관성(Semantic Consistency), 강건성(Robustness), 해석 가능성(Interpretability), 일반화(Generalization), 후속 작업 성능(Downstream Task Performance)에 따라 결정된다. 효과적인 잠재 변수 학습은 복잡한 관측 데이터를 효율적인 계산(Efficient Computation), 불확실성을 고려한 추론(Uncertainty-Aware Inference), 지식 전이(Knowledge Transfer), 다양한 환경에서의 지능적 행동(Intelligent Behavior)을 지원하는 내부 구조로 변환한다.

## 05.02 Disentangled Representation

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

분리된 표현 학습(Disentangled Representation Learning)은 서로 다른 내재적 변동 요인(Underlying Factors of Variation)이 개별 변수 또는 변수 그룹으로 표현되도록 잠재 공간(Latent Space)을 구성하는 접근 방식이다. 여러 특성을 분리할 수 없는 수치적 구조에 인코딩하는 대신, 분리된 표현은 잠재 차원(Latent Dimension)과 관측 데이터(Observed Data)의 의미 있는 속성 사이에 더욱 해석 가능한 관계를 구축하고자 한다. 이러한 구조적 구성은 표현의 활용성(Representation Usability)을 향상시킬 수 있다.

일반적인 표현 학습(Representation Learning)에서 신경망(Neural Network)은 개별 잠재 차원이 여러 특성을 동시에 인코딩하는 얽힌 표현(Entangled Representation)을 형성하는 경우가 많다. 예를 들어, 얼굴 이미지(Facial Image)를 표현하는 잠재 변수(Latent Variable)는 정체성(Identity), 표정(Expression), 방향(Orientation), 조명(Illumination)에 관한 정보를 동시에 포함할 수 있다. 따라서 이러한 변수를 수정하면 여러 시각적 속성(Visual Property)이 동시에 변화하여 독립적인 조작(Independent Manipulation)과 해석(Interpretation)이 어려워질 수 있다.

분리된 표현(Disentangled Representation)은 이러한 내재적 특성을 서로 구별할 수 있는 구성 요소(Component)로 분리하고자 한다. 이상적인 경우 하나의 잠재 변수는 객체의 방향(Object Orientation)을 표현하고, 다른 변수는 조명(Illumination)을 표현하며, 또 다른 변수는 객체의 정체성(Object Identity)을 설명할 수 있다. 특정 변수를 변경하면 관련 없는 속성은 유지하면서 해당 변수와 연관된 특성만 수정된다. 이러한 구조적 구성은 학습된 표현(Learned Representation)을 더욱 정밀하게 조작할 수 있도록 지원한다.

분리 표현(Disentanglement)의 수학적 기반(Mathematical Foundation)은 서로 다른 변동 원인(Source of Variation)을 설명하는 잠재 요인(Latent Factor)의 집합을 통해 관측 가능한 데이터를 표현하는 것이다. 인코더(Encoder)는 관측 데이터를 잠재 좌표(Latent Coordinates)로 변환하고, 디코더(Decoder) 또는 후속 작업 모델(Downstream Model)은 이러한 좌표를 해석한다. 학습 목적(Learning Objective)은 각각의 잠재 구성 요소가 서로 구별되는 요인을 포착하도록 유도하지만, 일반적으로 재구성(Reconstruction)만으로 의미 있는 분리를 보장할 수는 없다.

통계적 독립성(Statistical Independence)은 독립적인 잠재 변수가 정보의 중복성(Redundancy)을 감소시키고 해석을 단순화할 수 있기 때문에 분리된 표현과 밀접하게 관련된다. 그러나 통계적 독립성이 반드시 의미적 독립성(Semantic Independence)을 의미하는 것은 아니다. 표현은 수학적으로 독립적이지만 인간이 인식할 수 있는 의미가 부족한 변수를 포함할 수 있다. 반면 실제 환경의 의미 있는 요인들은 환경적 제약(Environmental Constraint)이나 물리적 제약(Physical Constraint)으로 인해 상관관계(Correlation)를 나타낼 수 있다.

변분 오토인코더(Variational Autoencoder, VAE)는 확률적 잠재 변수(Probabilistic Latent Variable)와 분포 정규화(Distributional Regularization)를 도입함으로써 분리된 표현 학습의 중요한 기반을 제공한다. 인코더는 근사 사후 확률 분포(Approximate Posterior Distribution)를 추정하고, 디코더는 샘플링된 잠재 벡터(Latent Vector)로부터 관측 데이터를 재구성한다. 잠재 분포(Latent Distribution)가 사전에 정의된 사전 확률 분포(Prior Distribution)에 가까워지도록 정규화하면 구조적 조직화(Structural Organization)를 유도할 수 있지만, 일반적인 변분 학습 목적(Variational Objective)이 분리 표현을 보장하는 것은 아니다.

베타 변분 오토인코더(Beta Variational Autoencoder, Beta-VAE)는 분포 정규화 항(Distributional Regularization Term)에 가중치 계수(Weighting Coefficient)를 도입함으로써 기존의 변분 오토인코더를 확장한다. 이러한 계수를 증가시키면 잠재 변수를 통해 전달되는 정보를 제한하고 요인별로 분해된 표현(Factorized Representation)을 형성하도록 유도할 수 있다. 그러나 과도한 정규화(Excessive Regularization)는 재구성 품질(Reconstruction Quality)을 저하시키거나 중요한 특성을 제거하며, 비활성 잠재 차원(Inactive Latent Dimension)을 발생시킬 수 있다.

다른 접근 방식은 총상관(Total Correlation)과 같은 측정 지표를 통해 잠재 변수 사이의 의존성(Dependency)에 명시적으로 페널티(Penalty)를 부과한다. 총상관은 여러 변수의 결합 확률 분포(Joint Distribution)를 각각의 주변 확률 분포(Marginal Distribution)의 곱과 비교함으로써 변수 전체의 통계적 의존성(Statistical Dependence)을 정량화한다. 이러한 페널티를 적용하는 모델은 재구성, 예측(Prediction), 후속 학습 작업(Downstream Learning Task)에 필요한 충분한 정보를 보존하면서 불필요한 의존성을 감소시키고자 한다.

지도 기반 분리 표현 학습(Supervised Disentanglement)은 명시적으로 레이블이 지정된 변동 요인(Labeled Factors of Variation)을 활용하여 표현 학습을 유도한다. 예를 들어, 학습 데이터(Training Data)에는 객체의 위치(Position), 방향(Orientation), 형태(Shape), 재질 특성(Material Property)을 설명하는 주석(Annotation)이 포함될 수 있다. 이러한 주석은 원하는 잠재 공간의 구조에 관한 직접적인 정보를 제공한다. 지도 학습 정보(Supervision)는 의미적 정렬(Semantic Alignment)을 향상시킬 수 있지만, 복잡한 데이터세트에서 포괄적인 요인 수준 주석(Factor-Level Annotation)을 확보하는 것은 비용이 많이 들고 현실적으로 어려운 경우가 많다.

약지도 학습(Weakly Supervised Learning)과 자기지도 학습(Self-Supervised Learning) 기반 접근 방식은 제한된 주석(Limited Annotation), 쌍으로 구성된 관측 데이터(Paired Observation), 시간적 관계(Temporal Relationship), 제어된 변환(Controlled Transformation)을 활용하여 분리 표현을 달성하고자 한다. 예를 들어, 서로 다른 조명 조건에서 촬영된 동일한 객체의 두 이미지는 어떤 특성이 변하지 않고 유지되는지에 관한 정보를 제공한다. 이러한 관계는 완전한 레이블(Complete Label)을 요구하지 않으면서 안정적인 객체 속성(Stable Object Property)과 변화하는 환경 조건(Changing Environmental Condition)을 분리하도록 모델을 유도할 수 있다.

식별 가능성(Identifiability)은 분리된 표현 학습에서 여전히 근본적인 이론적 과제(Theoretical Challenge)로 남아 있다. 여러 잠재 변환(Latent Transformation)이 동일한 관측 데이터 분포(Observable Data Distribution)를 설명하면서도 개별 변수에 서로 다른 의미를 부여할 수 있다. 적절한 귀납적 편향(Inductive Bias), 지도 학습 정보(Supervision), 데이터 생성 과정(Data Generation Process)에 관한 가정이 없다면 순수한 비지도 학습(Unsupervised Learning)은 일반적으로 고유하고 의미 있는 내재적 요인의 복원(Recovery)을 보장할 수 없다.

분리된 표현은 생성형 인공지능(Generative AI)에서 생성 콘텐츠(Generated Content)를 제어하면서 수정할 수 있도록 지원하기 때문에 특히 중요하다. 생성 모델(Generative Model)은 사용자가 특정 잠재 방향(Latent Direction)을 통해 객체의 형태(Shape), 색상(Color), 방향(Orientation), 시각적 스타일(Visual Style)을 조정할 수 있도록 지원할 수 있다. 효과적인 제어(Effective Control)는 이러한 방향의 일관성(Consistency)과 생성된 출력의 다른 부분에 의도하지 않은 변화(Unintended Change)를 발생시키지 않으면서 목표 특성을 수정할 수 있는 능력에 의존한다.

로보틱스(Robotics)와 체화 인공지능(Embodied AI)에서 분리 표현은 환경적 속성(Environmental Property), 로봇 구성 상태(Robot Configuration), 객체 특성(Object Characteristic), 작업 관련 정보(Task-Related Information)를 구별하는 데 도움을 줄 수 있다. 물리적 상태 변수(Physical State Variable)를 관련 없는 시각적 변동(Irrelevant Visual Variation)으로부터 분리하면 인식(Perception), 상태 추정(State Estimation), 정책 학습(Policy Learning)을 향상시킬 수 있다. 그러나 의미 있는 의존성이 존재하는 영역에서 독립성을 강제하기보다는 물리적 요인 사이의 중요한 상호작용(Interaction)을 보존해야 한다.

분리 표현은 학습된 요인을 서로 다른 작업과 환경에서 재사용할 수 있도록 함으로써 전이 학습(Transfer Learning)과 일반화(Generalization)에도 기여할 수 있다. 객체의 기하학적 구조(Object Geometry)를 조명 조건(Lighting Condition)으로부터 분리하는 모델은 익숙하지 않은 조명 환경에 더욱 효율적으로 적응할 수 있다. 마찬가지로 작업 관련 정보(Task-Relevant Information)를 도메인 특화 특성(Domain-Specific Characteristic)으로부터 분리하면 우연적 상관관계(Incidental Correlation)에 대한 의존성을 감소시키고 특정 분포 변화(Distribution Shift)에 대한 강건성(Robustness)을 향상시킬 수 있다.

분리된 표현을 평가하기 위해서는 잠재 요인의 분리 수준(Separation Level)과 실질적 유용성(Practical Usefulness)을 모두 분석해야 한다. 상호 정보량 격차(Mutual Information Gap, MIG), 분리성·완전성·정보성 기반 분리 평가(DCI Disentanglement), 분리된 속성 예측 가능성(Separated Attribute Predictability, SAP)과 같은 지표는 정량적 평가 관점(Quantitative Evaluation Perspective)을 제공한다. 제어된 잠재 변수 개입(Controlled Latent Intervention)과 후속 작업 실험(Downstream Experiment)은 개별 변수가 모델의 동작에 일관되고 의미 있는 변화를 발생시키는지 확인함으로써 이러한 평가 지표를 보완한다.

분리된 표현 학습은 궁극적으로 복잡한 관측 데이터를 해석 가능성(Interpretability), 제어 가능성(Controllability), 지식 재사용(Knowledge Reuse), 일반화(Generalization)를 지원하는 구조화된 내부 표현(Structured Internal Representation)으로 변환하고자 한다. 실제 환경의 요인들은 빈번하게 상호작용하기 때문에 완전한 분리(Complete Disentanglement)가 항상 달성 가능하거나 바람직한 것은 아니다. 따라서 효과적인 표현 설계(Representation Design)를 위해서는 요인 분리(Factor Separation), 정보 보존(Information Preservation), 재구성 충실도(Reconstruction Fidelity), 작업 특화 성능(Task-Specific Performance) 사이의 균형을 유지해야 한다.

## 05.03 Interpolation in Latent Space [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

잠재 공간 보간(Interpolation in Latent Space)은 학습된 표현 공간(Learned Representation Space)에서 두 개 이상의 잠재 벡터(Latent Vector) 사이에 중간 표현(Intermediate Representation)을 구성하는 기법이다. 관측 가능한 데이터(Observable Data)를 직접 결합하는 대신, 보간(Interpolation)은 내재적 특성(Underlying Characteristic)을 포착하는 내부 수치 표현(Internal Numerical Representation)에서 수행된다. 이러한 접근 방식은 연구자가 학습된 표현의 연속성(Continuity), 기하학적 구조(Geometric Organization), 의미적 일관성(Semantic Consistency)을 조사할 수 있도록 한다.

잠재 공간 보간의 근본적인 원리는 관측 데이터 사이의 의미 있는 관계가 잠재 표현(Latent Representation) 내부에 보존될 수 있다는 것이다. 두 개의 샘플(Sample)이 서로 다른 잠재 벡터로 인코딩되면 중간 좌표(Intermediate Coordinates)는 잠재적으로 두 샘플 사이의 전이적 특성(Transitional Characteristic)을 표현할 수 있다. 적절한 디코더(Decoder)는 이러한 중간 표현을 관측 가능한 출력(Observable Output)으로 변환하여 보간 경로(Interpolation Path)를 따라 학습된 특징(Learned Feature)이 어떻게 변화하는지를 보여준다.

선형 보간(Linear Interpolation)은 가장 단순하고 널리 사용되는 보간 기법이다. 두 개의 잠재 벡터 z1과 z2가 주어졌을 때, 중간 벡터(Intermediate Vector)는 z(t) = (1 - t)z1 + tz2로 계산되며, 여기서 t는 0부터 1까지의 범위를 가진다. t가 0이면 결과는 첫 번째 벡터에 대응하고, 1이면 두 번째 벡터를 생성한다. 중간값(Intermediate Value)은 원래의 잠재 표현을 연결하는 직선 경로(Straight Path)를 따라 가중 결합(Weighted Combination)을 생성한다.

입력 공간(Input Space)에서 직접 수행되는 보간과 달리, 잠재 공간 보간은 학습된 의미적 특성(Semantic Characteristic)을 반영하는 전환(Transition)을 생성할 수 있다. 예를 들어, 두 얼굴 이미지(Facial Image)의 픽셀 값(Pixel Value)을 평균화하면 시각적 구조가 중첩되거나 세부 정보가 흐려질 수 있다. 반면 모델이 적절하게 구성된 잠재 공간을 학습했다면 잠재 표현을 보간함으로써 얼굴 표정(Facial Expression), 방향(Orientation), 외형(Appearance)의 점진적인 변화를 생성할 수 있다.

보간의 효과는 잠재 공간의 연속성(Latent Space Continuity)에 크게 의존한다. 이상적으로 연속적인 표현 공간(Continuous Representation Space)은 서로 인접한 잠재 좌표를 유사한 관측 가능 특성과 연결해야 한다. 그러나 연속성만으로 모든 중간 벡터가 현실적인 샘플(Realistic Sample)을 표현한다는 것을 보장할 수는 없다. 유효한 잠재 표현 사이의 영역에는 충분히 학습되지 않은 구성(Configuration)이 포함될 수 있으며, 이로 인해 왜곡되거나 모호하거나 비현실적인 디코딩 출력(Decoded Output)이 생성될 수 있다.

오토인코더(Autoencoder)는 잠재 공간 보간을 조사하기 위한 실용적인 프레임워크(Practical Framework)를 제공한다. 두 개의 관측 데이터는 인코더(Encoder)에 의해 처리되어 각각에 대응하는 잠재 벡터를 획득한다. 중간 벡터는 보간 함수(Interpolation Function)를 사용하여 생성된 후 디코더로 전달된다. 재구성된 양 끝점(Reconstructed Endpoint)과 중간 출력(Intermediate Output)을 비교하면 모델이 정보를 어떻게 구성하는지, 그리고 전환 과정에서 의미 있는 구조적 관계(Structural Relationship)가 보존되는지를 확인할 수 있다.

변분 오토인코더(Variational Autoencoder, VAE)는 확률적 학습 목적(Probabilistic Training Objective)이 잠재 표현을 사전에 정의된 사전 확률 분포(Prior Distribution)에 따르도록 유도하기 때문에 보간 실험(Interpolation Experiment)에 특히 적합하다. 분포 정규화(Distributional Regularization)는 인코딩된 샘플 사이의 불규칙한 공백(Irregular Gap)을 감소시키고 중간 표현의 일관성을 향상시킬 수 있다. 그러나 보간 품질(Interpolation Quality)은 여전히 모델 용량(Model Capacity), 학습 데이터의 포괄 범위(Training Data Coverage), 정규화 강도(Regularization Strength)에 의존한다.

구면 선형 보간(Spherical Linear Interpolation, SLERP)은 잠재 벡터 사이의 각도 기반 경로(Angular Path)를 따라 이동함으로써 기존의 선형 보간에 대한 대안을 제공한다. 이러한 접근 방식은 표현이 정규화(Normalization)되어 있거나 특정 반지름(Characteristic Radius) 주변에 집중된 고차원 확률 분포(High-Dimensional Distribution)에서 샘플링되는 경우에 특히 유용하다. 구면 보간(Spherical Interpolation)은 적절한 조건에서 벡터의 크기(Vector Magnitude)를 보존하고 일반적인 학습 표현과 상당히 다른 중간 영역(Intermediate Region)을 피하는 데 도움을 줄 수 있다.

학습된 잠재 공간의 기하학적 구조(Geometry)는 비선형적(Nonlinear)일 수 있으며, 이는 잠재 벡터 사이의 직선 경로가 반드시 의미 있는 전환에 대응하지는 않는다는 것을 의미한다. 다양체 인식 보간(Manifold-Aware Interpolation)은 내재적 데이터 구조(Underlying Data Structure)와 일관성을 유지하는 궤적(Trajectory)을 따르고자 한다. 측지선 보간(Geodesic Interpolation)은 디코더에 의해 유도되는 변화를 포함한 국소적 기하학적 속성(Local Geometric Property)을 고려하여 관측 데이터 사이의 의미 있는 관계를 더욱 효과적으로 보존하는 경로를 식별할 수 있다.

분리된 표현(Disentangled Representation)은 서로 다른 변동 요인(Factors of Variation)을 분리함으로써 잠재 공간 보간의 제어 가능성(Controllability)을 향상시킬 수 있다. 모든 잠재 차원(Latent Dimension)을 동시에 보간하는 대신, 다른 변수는 고정된 상태로 유지하면서 선택된 변수 또는 부분 공간(Subspace)을 수정할 수 있다. 예를 들어, 객체의 정체성(Object Identity)과 재질 특성(Material Property)을 상대적으로 안정적으로 유지하면서 객체의 방향(Object Orientation)을 점진적으로 변경할 수 있다. 이러한 선택적 보간(Selective Interpolation)은 학습된 특성의 제어된 분석(Controlled Analysis)과 조작(Manipulation)을 지원한다.

생성 모델(Generative Model)은 표현 품질(Representation Quality)을 조사하고 전이적 콘텐츠(Transitional Content)를 생성하기 위해 잠재 공간 보간을 빈번하게 활용한다. 생성적 적대 신경망(Generative Adversarial Network, GAN)은 샘플링된 잠재 벡터 사이에서 보간을 수행할 수 있으며, 잠재 확산 모델(Latent Diffusion Model)은 인코딩된 표현(Encoded Representation)이나 조건화 정보(Conditioning Information)를 보간할 수 있다. 이러한 연산은 시각적 외형(Visual Appearance), 구성(Composition), 의미적 속성(Semantic Attribute)의 점진적인 변화를 생성할 수 있지만, 그 효과는 특정 생성 아키텍처(Generative Architecture)에 의존한다.

실용적인 구현(Practical Implementation)은 일반적으로 두 개의 대표 샘플(Representative Sample)을 선택하고 학습된 인코더(Trained Encoder)를 사용하여 각각의 잠재 벡터를 추출하는 과정에서 시작된다. 이후 사전에 정의된 값의 시퀀스(Predefined Sequence of Values)에 따라 보간 계수(Interpolation Coefficient)를 변화시켜 중간 표현을 생성한다. 각각의 표현은 독립적으로 디코딩(Decoding)된다. 일관된 전처리(Consistent Preprocessing), 평가 모드(Evaluation Mode), 제어된 확률적 샘플링(Controlled Stochastic Sampling)은 관측된 차이가 주로 보간 과정에서 발생하도록 보장하는 데 도움을 준다.

보간 품질은 정량적 측정(Quantitative Measurement)과 정성적 분석(Qualitative Analysis)을 모두 활용하여 평가해야 한다. 재구성 오차(Reconstruction Error)는 양 끝점의 충실도(Endpoint Fidelity)를 평가할 수 있으며, 지각적 유사도 측정(Perceptual Similarity Measure)은 연속적인 출력 사이의 변화를 특성화할 수 있다. 의미적 일관성(Semantic Consistency), 속성 보존(Attribute Preservation), 전환의 부드러움(Transition Smoothness)은 추가적인 평가 관점(Evaluation Perspective)을 제공한다. 그러나 시각적으로 부드러운 전환이 보간된 표현의 물리적 또는 의미적 타당성(Physical or Semantic Validity)을 반드시 입증하는 것은 아니다.

로보틱스(Robotics)와 체화 인공지능(Embodied AI)에서 잠재 공간 보간은 중간 환경 상태(Intermediate Environmental State), 객체 구성 상태(Object Configuration), 움직임 표현(Motion Representation)을 조사하는 데 활용될 수 있다. 학습된 상태 사이의 보간은 계획(Planning)이나 시뮬레이션(Simulation)에 유용한 후보를 제공할 수 있다. 그러나 중간 표현을 실제 로봇 제어(Robot Control)에 사용하기 전에 물리적 제약(Physical Constraint), 충돌 조건(Collision Condition), 시스템 동역학(System Dynamics), 운용 요구사항(Operational Requirement)에 대한 검증이 수행되어야 한다.

잠재 공간 보간은 데이터 증강(Data Augmentation)과 표현 일반화(Representation Generalization)에도 잠재적인 응용 가능성을 가진다. 중간 표현은 기존 학습 샘플 사이에 추가적인 변동(Additional Variation)을 도입하여 모델이 학습된 공간에서 충분히 표현되지 않은 영역(Underrepresented Region)을 탐색하도록 지원할 수 있다. 그러나 보간된 샘플(Interpolated Sample)은 모호한 레이블(Ambiguous Label)이나 비현실적인 특성 조합(Unrealistic Combination of Characteristics)을 발생시킬 수 있다. 따라서 이러한 샘플의 유용성은 후속 작업 성능(Downstream Performance)을 기준으로 검증되어야 한다.

잠재 공간 보간은 궁극적으로 인공지능(Artificial Intelligence) 모델이 내부 표현(Internal Representation)에서 지식을 어떻게 구성하는지를 이해하기 위한 실험적 메커니즘(Experimental Mechanism)을 제공한다. 의미 있는 전환은 유용한 연속성과 의미적 구조(Semantic Structure)를 나타낼 수 있으며, 일관성이 부족한 출력은 학습 과정이나 표현 설계(Representation Design)의 한계를 드러낼 수 있다. 효과적인 보간을 위해서는 기하학적 일관성(Geometric Consistency), 정보 보존(Information Preservation), 생성 충실도(Generative Fidelity), 응용 분야별 타당성(Application-Specific Validity) 사이의 균형을 유지해야 한다.

## 05.04 Latent Arithmetic

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

잠재 공간 산술 연산(Latent Arithmetic)은 학습된 표현 공간(Learned Representation Space)에서 잠재 벡터(Latent Vector)에 수학적 연산(Mathematical Operation)을 적용하는 것을 의미한다. 이러한 연산에는 데이터의 내재적 특성(Underlying Characteristic)을 조작하기 위한 벡터의 덧셈(Addition), 뺄셈(Subtraction), 스케일링(Scaling), 여러 벡터의 결합(Combination)이 포함된다. 잠재 공간 산술 연산은 관측 가능한 데이터를 직접 수정하는 대신 내부 표현(Internal Representation)에서 수행되며, 인공지능 모델이 의미적 관계(Semantic Relationship)와 구조화된 변환(Structured Transformation)을 탐색할 수 있도록 한다.

잠재 공간 산술 연산의 근본적인 원리는 특정 의미적 관계가 잠재 공간(Latent Space) 내부의 기하학적 관계(Geometric Relationship)로 표현될 수 있다는 것이다. 모델이 의미 있는 표현(Meaningful Representation)을 학습하면 잠재 벡터 사이의 차이는 특정 속성(Attribute)의 변화에 대응할 수 있다. 이러한 차이를 다른 벡터에 더하거나 빼면 서로 다른 샘플(Sample), 객체(Object), 의미적 범주(Semantic Category)에 걸쳐 유사한 변환을 재현할 수 있다.

간단한 사례로 서로 다른 조명 조건(Lighting Condition)에서 동일한 객체를 표현하는 두 개의 잠재 벡터를 고려할 수 있다. 밝은 조명(Brighter Illumination)에 해당하는 벡터에서 어두운 조명(Darker Illumination)에 해당하는 벡터를 빼면 조명의 변화를 나타낼 수 있는 방향 벡터(Direction Vector)가 생성된다. 잠재 공간의 구조적 구성(Organization)에 따라 이러한 방향을 다른 객체의 잠재 표현(Latent Representation)에 더하면 다른 특성을 보존하면서 밝기(Brightness)를 증가시킬 수 있다.

수학적으로 잠재 공간 산술 연산은 벡터 연산(Vector Operation)을 사용하여 표현할 수 있다. 잠재 벡터 za와 zb가 주어졌을 때, 두 벡터의 차이인 d = zb - za는 잠재 공간 내부의 변위(Displacement)를 나타낸다. 이러한 변위를 다른 벡터 zc에 적용하면 수정된 표현(Modified Representation)인 znew = zc + d가 생성된다. 추가적으로 스케일링 계수(Scaling Coefficient)를 활용하여 변환의 크기(Transformation Magnitude)를 제어할 수 있으며, 이를 통해 관련 특성을 점진적으로 수정할 수 있다.

단어 임베딩(Word Embedding)은 의미적 벡터 산술 연산(Semantic Vector Arithmetic)의 고전적인 사례를 제공한다. 단어 사이의 관계는 경우에 따라 근사적으로 일관된 벡터 방향(Vector Direction)을 통해 표현될 수 있다. 왕(King), 남성(Man), 여성(Woman), 여왕(Queen)을 활용하는 잘 알려진 유추 관계(Analogy)는 벡터의 뺄셈과 덧셈이 의미적 관계를 어떻게 포착할 수 있는지를 보여준다. 그러나 이러한 산술 연산은 보장된 논리적 추론(Logical Reasoning)이나 언어적 추론(Linguistic Reasoning)이 아니라 학습 데이터에서 획득한 통계적 패턴(Statistical Pattern)을 반영한다.

오토인코더(Autoencoder)는 인코딩(Encoding), 변환(Transformation), 디코딩(Decoding)을 통해 잠재 공간 산술 연산을 조사하기 위한 실용적인 프레임워크(Practical Framework)를 제공한다. 인코더(Encoder)는 관측 데이터를 잠재 벡터로 변환하고, 수학적 연산은 이러한 표현을 수정하며, 디코더(Decoder)는 결과 출력을 재구성한다. 원래의 관측 데이터와 수정된 관측 데이터(Modified Observation)를 비교하면 잠재 변환(Latent Transformation)이 의미 있는 속성에 대응하는지, 또는 다른 특성에 의도하지 않은 변화(Unintended Change)를 발생시키는지를 확인할 수 있다.

변분 오토인코더(Variational Autoencoder, VAE)는 확률적 표현 학습(Probabilistic Representation Learning)과 분포 정규화(Distributional Regularization)를 통해 잠재 공간 산술 연산을 지원할 수 있다. 변분 오토인코더의 학습 목적(Training Objective)은 잠재 벡터가 더욱 체계적으로 구성된 표현 공간에 위치하도록 유도한다. 그러나 산술 연산은 잠재 벡터를 학습된 확률 분포(Learned Distribution)에서 확률이 낮은 영역(Low-Probability Region)으로 이동시켜 비현실적인 출력(Unrealistic Output)을 생성할 수 있다. 따라서 분포 일관성(Distributional Consistency)을 유지하는 것은 중요한 고려사항이다.

생성적 적대 신경망(Generative Adversarial Network, GAN)은 특정 잠재 방향(Latent Direction)이 의미 있는 시각적 속성(Visual Attribute)에 대응할 수 있음을 보여주었다. 이러한 공간에서 수행되는 연산은 얼굴 표정(Facial Expression), 객체의 방향(Object Orientation), 헤어스타일(Hairstyle), 환경 조건(Environmental Condition)을 수정할 수 있다. 이러한 변환의 효과는 아키텍처(Architecture), 학습 데이터 분포(Training Distribution), 잠재 표현 구조(Latent Representation Structure)에 의존한다. 개별 방향은 서로 상관관계가 있는 여러 속성(Correlated Attribute)에 동시에 영향을 미칠 수도 있다.

분리된 표현 학습(Disentangled Representation Learning)은 내재적 요인(Underlying Factor) 사이의 불필요한 의존성(Dependency)을 감소시킴으로써 잠재 공간 산술 연산을 향상시킬 수 있다. 특정 속성이 서로 구별되는 잠재 차원(Latent Dimension)이나 부분 공간(Subspace)으로 표현되면 수학적 연산을 통해 해당 특성을 더욱 선택적으로 조작할 수 있다. 그러나 완전한 의미적 분리(Complete Semantic Separation)는 거의 보장되지 않으며, 실제 환경의 속성들이 빈번하게 상호작용하기 때문에 변환 과정에서 부수적인 변화(Secondary Change)가 발생할 수 있다.

의미 있는 잠재 방향을 식별하기 위해서는 단일 관측 데이터 쌍에 의존하기보다는 여러 사례를 분석해야 하는 경우가 많다. 연구자는 특정 특성을 포함하는 샘플과 포함하지 않는 샘플의 평균 잠재 표현(Average Latent Representation) 사이의 차이를 계산함으로써 속성 방향(Attribute Direction)을 추정할 수 있다. 이러한 접근 방식은 샘플 특화 잡음(Sample-Specific Noise)을 감소시킬 수 있지만, 상관관계가 있는 다른 속성의 차이가 여전히 추정된 방향(Estimated Direction)에 영향을 미칠 수 있다.

잠재 공간 산술 연산은 더욱 복잡한 변환(Complex Transformation)을 생성하기 위해 여러 의미적 방향(Semantic Direction)을 결합할 수 있다. 예를 들어, 객체의 방향(Object Orientation), 조명(Illumination), 표면 외형(Surface Appearance)과 관련된 개별 방향을 가중 덧셈(Weighted Addition)을 통해 결합할 수 있다. 그러나 개별적으로 적용할 때 독립적으로 보이는 변환도 함께 적용하면 서로 상호작용할 수 있다. 따라서 비선형 관계(Nonlinear Relationship)는 단순한 벡터 합성(Vector Composition)의 예측 가능성(Predictability)을 제한할 수 있다.

잠재 공간의 기하학적 구조(Geometry)는 산술 연산에 중요한 제약을 부과한다. 학습된 표현은 균일하게 분포된 유클리드 공간(Euclidean Space)이 아니라 비선형 다양체(Nonlinear Manifold)에 위치할 수 있다. 수학적으로 유효한 벡터 연산(Mathematically Valid Vector Operation)이 반드시 의미적 또는 물리적으로 타당한 표현을 생성하는 것은 아니다. 큰 규모의 변환은 잠재 벡터를 학습 데이터가 충분히 뒷받침하는 영역에서 벗어나게 하여 재구성 오차(Reconstruction Error), 의미적 불일치(Semantic Inconsistency), 예상하지 못한 출력(Unexpected Output)을 발생시킬 수 있다.

로보틱스(Robotics)와 체화 인공지능(Embodied AI)에서 잠재 공간 산술 연산은 객체 구성 상태(Object Configuration), 환경 조건(Environmental Condition), 로봇 상태(Robot State)와 관련된 표현의 조작을 지원할 수 있다. 예를 들어, 학습된 변위 방향(Learned Displacement Direction)은 객체의 위치(Position)나 방향(Orientation)의 변화를 설명할 수 있다. 이러한 변환은 예측 모델링(Predictive Modeling)과 계획(Planning)을 지원할 수 있지만, 그 출력은 물리적 제약(Physical Constraint), 시스템 동역학(System Dynamics), 운용 안전 요구사항(Operational Safety Requirement)을 충족해야 한다.

잠재 공간 산술 연산은 기존 표현의 제어된 변동(Controlled Variation)을 생성함으로써 데이터 증강(Data Augmentation)과 전이 학습(Transfer Learning)에도 기여할 수 있다. 특정 샘플 그룹에서 학습된 속성 방향(Attribute Direction)을 다른 그룹에 적용하면 추가적인 관측 데이터를 수집하지 않고도 유용한 변동을 도입할 수 있다. 그러나 성공적인 전이(Successful Transfer)는 의미적 방향이 서로 다른 범주(Category), 환경(Environment), 데이터 분포(Data Distribution)에 걸쳐 일관성을 유지하는지에 따라 결정된다.

잠재 공간 산술 연산을 평가하기 위해서는 의미적 정확도(Semantic Accuracy), 변환 일관성(Transformation Consistency), 속성 보존(Attribute Preservation), 후속 작업 성능(Downstream Task Performance)을 분석해야 한다. 제어된 실험(Controlled Experiment)을 통해 관련 없는 속성이 안정적으로 유지되는 동안 의도한 특성이 변화하는지를 측정할 수 있다. 다양한 샘플과 변환 크기(Transformation Magnitude)에 걸친 비교는 비선형적 동작(Nonlinear Behavior), 표현 편향(Representation Bias), 학습된 의미적 방향의 일반화(Generalization) 한계를 식별하는 데 도움을 준다.

잠재 공간 산술 연산은 궁극적으로 학습된 표현 공간에 인코딩된 지식(Knowledge)을 탐색하고 조작하기 위한 메커니즘(Mechanism)을 제공한다. 이러한 연산의 효과는 수학적 관계(Mathematical Relationship)가 의미 있는 의미적 관계(Semantic Relationship) 또는 물리적 관계(Physical Relationship)에 어느 정도 대응하는지에 따라 결정된다. 신뢰할 수 있는 응용(Reliable Application)을 위해서는 기하학적 일관성(Geometric Consistency), 표현 품질(Representation Quality), 분포 타당성(Distributional Validity), 제어 가능성(Controllability), 작업 관련 정보의 보존(Preservation of Task-Relevant Information) 사이의 균형을 유지해야 한다.

## 05.05 Generative Model Latent Spaces

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

생성 모델의 잠재 공간(Generative Model Latent Space)은 인공지능 모델이 학습 데이터(Training Data)에 내재된 패턴(Pattern), 구조(Structure), 통계적 관계(Statistical Relationship)를 포착하는 내부 표현 공간(Internal Representation Space)이다. 생성 모델(Generative Model)은 기존 관측 데이터를 직접 재현하는 대신 학습된 표현(Learned Representation)으로부터 새로운 샘플(Sample)을 구성할 수 있다. 이러한 잠재 공간의 구조적 구성(Organization)은 생성 품질(Generation Quality), 다양성(Diversity), 제어 가능성(Controllability), 의미적 일관성(Semantic Consistency)에 영향을 미친다.

생성 모델은 일반적으로 잠재 변수(Latent Variable)와 관측 가능한 출력(Observable Output) 사이의 관계를 구축한다. 잠재 변수는 생성된 샘플의 특성을 형성하는 숨겨진 요인(Hidden Factor)을 표현한다. 생성 모델은 서로 다른 잠재 구성(Latent Configuration)을 샘플링(Sampling)함으로써 학습 과정에서 획득한 패턴을 반영하는 다양한 출력을 생성할 수 있다. 이러한 메커니즘(Mechanism)은 이미지(Image), 오디오(Audio), 텍스트(Text), 기타 복잡한 데이터를 생성하기 위한 수학적 기반(Mathematical Foundation)을 제공한다.

확률적 생성 모델링(Probabilistic Generative Modeling)은 일반적으로 잠재 변수에 대한 사전 확률 분포(Prior Distribution) p(z)와 관측 데이터를 설명하는 조건부 확률 분포(Conditional Distribution) p(x\|z)를 도입한다. 생성된 관측 데이터의 주변 확률 분포(Marginal Distribution)는 가능한 잠재 구성에 대해 적분(Integration)하거나 합산(Summation)함으로써 얻어진다. 학습 과정은 내재적 데이터 분포(Underlying Data Distribution)를 근사하고자 하며, 이를 통해 이전에 관측되지 않은 잠재 샘플(Latent Sample)로부터 새로운 관측 데이터를 생성할 수 있다.

변분 오토인코더(Variational Autoencoder, VAE)는 인코더(Encoder), 확률적 잠재 표현(Probabilistic Latent Representation), 디코더(Decoder)를 통해 생성적 잠재 공간(Generative Latent Space)을 구축한다. 인코더는 각각의 관측 데이터에 대한 근사 사후 확률 분포(Approximate Posterior Distribution)를 추정하며, 디코더는 샘플링된 잠재 벡터(Latent Vector)로부터 데이터를 재구성한다. 학습 과정은 재구성 정확도(Reconstruction Accuracy)와 분포 정규화(Distributional Regularization) 사이의 균형을 유지하여 추론(Inference)과 생성(Generation)을 모두 지원하는 표현을 형성하도록 유도한다.

변분 오토인코더의 사전 확률 분포는 일반적으로 표준 다변량 가우시안 분포(Standard Multivariate Gaussian Distribution)로 정의된다. 정규화(Regularization)는 인코딩된 표현(Encoded Representation)이 이러한 분포와 호환성을 유지하도록 유도하며, 이에 대응하는 입력 관측 데이터(Input Observation) 없이도 새로운 잠재 벡터를 샘플링할 수 있도록 한다. 그러나 과도한 정규화(Excessive Regularization)는 정보 보존(Information Preservation)을 저하시킬 수 있으며, 불충분한 정규화(Insufficient Regularization)는 체계적으로 구성되지 않은 잠재 영역(Latent Region)을 형성할 수 있다.

생성적 적대 신경망(Generative Adversarial Network, GAN)은 생성기(Generator)와 판별기(Discriminator) 사이의 적대적 학습(Adversarial Learning)을 통해 잠재 공간을 구성한다. 생성기는 무작위로 샘플링된 잠재 벡터를 합성 관측 데이터(Synthetic Observation)로 변환하며, 판별기는 이러한 데이터가 실제 데이터(Real Data)와 얼마나 유사한지를 평가한다. 경쟁적 최적화(Competitive Optimization)를 통해 생성기는 명시적인 인코더(Explicit Encoder)를 반드시 요구하지 않으면서 잠재 구성으로부터 현실적인 출력(Realistic Output)으로의 매핑(Mapping)을 학습한다.

고급 생성적 적대 신경망 아키텍처(Advanced Generative Adversarial Architecture)는 초기 무작위 벡터(Initial Random Vector)를 더욱 구조화된 표현으로 변환하는 중간 잠재 공간(Intermediate Latent Space)을 도입할 수 있다. 예를 들어, 스타일 기반 생성 모델(Style-Based Generative Model)은 서로 다른 생성 단계에서 시각적 특성(Visual Characteristic)에 영향을 미치기 위해 중간 표현(Intermediate Representation)을 활용한다. 이러한 아키텍처는 속성 조작(Attribute Manipulation)을 향상시킬 수 있지만, 개별 잠재 방향(Latent Direction)은 여전히 서로 상관관계가 있는 여러 요인(Correlated Factor)을 인코딩할 수 있다.

확산 모델(Diffusion Model)은 잡음(Noise)에 의해 손상된 데이터를 점진적으로 복원하는 학습된 과정을 통해 관측 데이터를 생성한다. 잠재 확산 모델(Latent Diffusion Model, LDM)은 이러한 과정을 원래의 입력 공간(Input Space)에서 직접 수행하는 대신 압축된 표현 공간(Compressed Representation Space)에서 수행한다. 오토인코더(Autoencoder)와 잠재 잡음 제거 네트워크(Latent Denoising Network)를 결합함으로써 이러한 아키텍처는 상당한 생성 능력(Generative Capability)을 유지하면서 계산 요구사항(Computational Requirement)을 감소시킬 수 있다.

확산 모델의 잠재 공간은 일반적인 오토인코더와 생성적 적대 신경망에서 발견되는 잠재 공간과 차이가 있다. 생성 과정은 잠재 벡터에서 출력으로의 단일 직접 변환(Direct Transformation)이 아니라 일련의 중간 잡음 상태(Intermediate Noisy State)를 포함한다. 텍스트 임베딩(Text Embedding)이나 구조적 가이드(Structural Guidance)와 같은 조건화 정보(Conditioning Information)는 잡음 제거 궤적(Denoising Trajectory)에 영향을 미치며, 생성된 콘텐츠의 의미적 특성(Semantic Characteristic)을 결정할 수 있다.

생성적 잠재 공간의 기하학적 구조(Geometric Organization)는 내부 표현의 변화가 관측 가능한 출력에 어떻게 영향을 미치는지를 결정한다. 부드럽게 구성된 공간(Smoothly Organized Space)은 생성된 샘플 사이의 의미 있는 보간(Interpolation)을 지원할 수 있으며, 구조화된 잠재 방향(Structured Latent Direction)은 특정 속성의 산술적 조작(Arithmetic Manipulation)을 가능하게 할 수 있다. 그러나 기하학적 연속성(Geometric Continuity)이 의미적 일관성을 보장하는 것은 아니며, 중간 구성(Intermediate Configuration)은 비현실적인 결과(Unrealistic Result)를 생성할 수 있다.

분리된 표현 학습(Disentangled Representation Learning)은 내재적 변동 요인(Underlying Factors of Variation)을 분리함으로써 생성적 잠재 공간의 제어 가능성을 향상시킬 수 있다. 이상적으로 서로 다른 잠재 차원(Latent Dimension)이나 부분 공간(Subspace)은 객체의 정체성(Object Identity), 방향(Orientation), 색상(Color), 조명(Illumination)과 같이 구별 가능한 특성을 표현한다. 이러한 표현의 선택적 수정(Selective Modification)은 제어된 생성(Controlled Generation)을 지원할 수 있지만, 적절한 가정(Assumption)이 없다면 완전한 분리(Complete Disentanglement)를 달성하기는 어렵다.

조건부 생성 모델(Conditional Generative Model)은 생성 과정(Generation Process)에 추가적인 정보를 통합함으로써 잠재 공간 조작(Latent Space Manipulation)을 확장한다. 조건(Condition)에는 클래스 레이블(Class Label), 텍스트 설명(Textual Description), 센서 관측 데이터(Sensor Observation), 작업 명세(Task Specification)가 포함될 수 있다. 잠재 변수와 조건화 정보를 결합하면 모델은 명시적으로 지정되지 않은 특성에 대한 유연성(Flexibility)을 유지하면서 특정 요구사항을 충족하는 다양한 출력(Diverse Output)을 생성할 수 있다.

잠재 공간의 차원성(Latent Space Dimensionality)은 중요한 아키텍처 설계 고려사항(Architectural Design Consideration)이다. 저차원 표현(Low-Dimensional Representation)은 계산 효율성(Computational Efficiency)을 향상시키고 압축적인 인코딩(Compact Encoding)을 유도할 수 있지만, 중요한 정보를 제거할 수 있다. 고차원 표현(High-Dimensional Representation)은 복잡한 특성을 보존할 수 있지만 계산 비용(Computational Cost)을 증가시키고 의미적 구조화(Semantic Organization)를 더욱 복잡하게 만들 수 있다. 적절한 차원성은 데이터 복잡도(Data Complexity)와 생성 목적(Generation Objective)에 따라 결정된다.

로보틱스(Robotics)와 체화 인공지능(Embodied AI)에서 생성적 잠재 공간은 환경 구성(Environmental Configuration), 가능한 미래 상태(Possible Future State), 객체 상호작용(Object Interaction), 움직임 패턴(Motion Pattern)을 표현할 수 있다. 이러한 표현을 샘플링하면 시뮬레이션(Simulation), 월드 모델링(World Modeling), 합성 학습 데이터 생성(Synthetic Training Data Generation), 예측 기반 계획(Predictive Planning)을 지원할 수 있다. 그러나 생성된 상태(Generated State)와 궤적(Trajectory)은 물리 법칙(Physical Law), 환경적 제약(Environmental Constraint), 시스템 동역학(System Dynamics)에 따라 검증되어야 한다.

생성적 잠재 공간을 평가하기 위해서는 생성된 출력의 시각적 현실성(Visual Realism)이나 통계적 품질(Statistical Quality)을 분석하는 것 이상의 접근이 필요하다. 중요한 고려사항에는 샘플 다양성(Sample Diversity), 분포 포괄성(Distribution Coverage), 보간의 부드러움(Interpolation Smoothness), 속성 제어 가능성(Attribute Controllability), 재구성 충실도(Reconstruction Fidelity), 후속 작업 유용성(Downstream Usefulness)이 포함된다. 또한 생성된 표현이 학습 데이터의 편향(Training Bias)을 재현하거나 희귀 조건(Rare Condition)을 누락하거나 물리적으로 일관되지 않은 구성(Physically Inconsistent Configuration)을 생성하는지도 조사해야 한다.

생성 모델의 잠재 공간은 궁극적으로 학습된 통계적 지식(Learned Statistical Knowledge)을 새로운 관측 데이터와 구조화된 가능성(Structured Possibility)으로 변환하기 위한 계산적 기반(Computational Foundation)을 제공한다. 이러한 잠재 공간의 효과는 표현의 기하학적 구조(Representation Geometry), 확률적 모델링(Probabilistic Modeling), 아키텍처 설계(Architectural Design), 학습 목적(Training Objective) 사이의 관계에 따라 결정된다. 신뢰할 수 있는 생성 시스템(Reliable Generative System)을 구축하기 위해서는 출력 품질(Output Quality), 다양성(Diversity), 의미적 구조화(Semantic Organization), 계산 효율성(Computational Efficiency), 응용 분야별 타당성(Application-Specific Validity) 사이의 균형을 유지해야 한다.

## 05.06 Latent Space Visualization [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

잠재 공간 시각화(Latent Space Visualization)는 고차원 잠재 벡터(High-Dimensional Latent Vector)를 해석 가능한 형태(Interpretable Form)로 변환함으로써 학습된 표현(Learned Representation)의 내부 구조(Internal Organization)를 조사하는 기법이다. 신경망(Neural Network)은 빈번하게 수백 또는 수천 개의 차원에 걸쳐 정보를 인코딩(Encoding)하기 때문에 이러한 표현을 직접 조사하기는 어렵다. 시각화(Visualization)는 잠재 공간(Latent Space) 내부의 의미적 관계(Semantic Relationship), 기하학적 구조(Geometric Structure), 패턴(Pattern)을 조사하기 위한 실용적인 메커니즘(Practical Mechanism)을 제공한다.

잠재 공간 시각화의 주요 목적은 인공지능(Artificial Intelligence) 모델이 내부적으로 정보를 어떻게 구성하는지를 이해하는 것이다. 유사한 특성을 가진 관측 데이터(Observation)는 서로 인접한 영역(Neighboring Region)에 위치할 수 있으며, 서로 다른 의미적 속성(Semantic Property)을 가진 샘플(Sample)은 구별 가능한 그룹(Distinguishable Group)을 형성할 수 있다. 이러한 관계를 조사하면 학습된 표현이 의미 있는 패턴(Meaningful Pattern)을 포착하는지, 또는 주로 학습 데이터(Training Data)의 피상적 특성(Superficial Characteristic)을 반영하는지를 확인할 수 있다.

차원 축소(Dimensionality Reduction)는 인간의 지각(Human Perception)이 일반적으로 2차원(Two-Dimensional) 또는 3차원(Three-Dimensional) 공간적 배치(Spatial Arrangement)를 해석하는 데 제한되기 때문에 잠재 공간 시각화의 근본적인 구성 요소이다. 차원 축소 기법은 선택된 속성을 보존하면서 고차원 표현(High-Dimensional Representation)을 저차원 좌표(Low-Dimensional Coordinates)로 변환하고자 한다. 서로 다른 기법은 분산(Variance), 이웃 관계(Neighborhood Relationship), 또는 보다 광범위한 기하학적 구조를 중점적으로 고려한다.

주성분 분석(Principal Component Analysis, PCA)은 데이터세트(Dataset)에서 가장 큰 분산과 관련된 직교 방향(Orthogonal Direction)을 식별하는 고전적인 선형 차원 축소(Linear Dimensionality Reduction) 기법이다. 잠재 벡터를 첫 번째 두 개 또는 세 개의 주성분(Principal Component)에 투영(Projection)하면 지배적인 표현 패턴(Dominant Representation Pattern)에 대한 해석 가능한 개요를 얻을 수 있다. 그러나 가장 큰 분산을 포함하는 방향이 반드시 가장 중요한 의미적 특성(Semantic Characteristic)에 대응하는 것은 아니다.

t-분포 확률적 이웃 임베딩(T-distributed Stochastic Neighbor Embedding, t-SNE)은 국소적 이웃 관계(Local Neighborhood Relationship)를 보존하도록 설계된 비선형 차원 축소(Nonlinear Dimensionality Reduction) 기법이다. 이 기법은 고차원 표현 사이의 유사도(Similarity)를 확률 분포(Probability Distribution)로 변환하고 저차원 배치(Low-Dimensional Arrangement)를 최적화한다. t-SNE는 국소적 군집(Local Cluster)을 드러낼 수 있지만, 분리된 그룹 사이의 거리(Distance)와 시각적으로 나타나는 그룹의 크기는 신중하게 해석해야 한다.

균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)은 이웃 관계에 대한 그래프 기반 표현(Graph-Based Representation)을 구성하고 저차원 임베딩(Low-Dimensional Embedding)을 최적화한다. 이 기법은 보다 광범위한 구조적 구성의 일부 특성을 유지하면서 국소적 구조(Local Structure)에 대한 유용한 시각화를 제공할 수 있다. 그러나 그 결과는 하이퍼파라미터 설정(Hyperparameter Setting), 거리 측정 지표(Distance Metric), 표현 공간의 내재적 기하학적 구조(Underlying Geometry)에 관한 가정(Assumption)에 의존한다.

실용적인 시각화 작업 흐름(Visualization Workflow)은 대표적인 관측 데이터(Representative Observation)를 선택하고 학습된 모델(Trained Model)을 사용하여 해당 잠재 벡터를 추출하는 과정에서 시작된다. 이러한 벡터는 관측 데이터마다 하나의 표현을 포함하는 수치 행렬(Numerical Matrix)로 수집된다. 이후 적절한 전처리(Preprocessing)와 차원 축소가 적용된다. 투영된 좌표(Projected Coordinates)를 원래의 관측 데이터와 연결하기 위해서는 일관된 샘플 순서(Sample Ordering)와 관련 메타데이터(Metadata)를 유지하는 것이 필수적이다.

투영된 표현(Projected Representation)이 의미 있는 속성(Meaningful Attribute)과 연결되면 시각화는 더욱 유용한 정보를 제공한다. 클래스 레이블(Class Label), 환경 조건(Environmental Condition), 객체 정체성(Object Identity), 연속형 측정값(Continuous Measurement)을 활용하여 투영 공간(Projected Space) 내부의 관측 데이터를 구별할 수 있다. 이러한 속성을 공간적 배치와 비교하면 연구자는 표현이 작업 관련 정보(Task-Relevant Information), 방해 요인(Nuisance Factor), 예상하지 못한 상관관계(Unexpected Correlation)를 인코딩하는지를 조사할 수 있다.

오토인코더(Autoencoder)와 변분 오토인코더(Variational Autoencoder, VAE)는 잠재 공간의 구조적 구성(Latent Space Organization)을 조사하기 위한 유용한 프레임워크(Framework)를 제공한다. 잠재 표현(Latent Representation)이 두 개의 차원으로만 구성되는 경우 추가적인 차원 축소 없이 인코딩된 관측 데이터를 직접 조사할 수 있다. 고차원 표현에는 투영 기법(Projection Technique)이 필요하다. 인코딩된 샘플(Encoded Sample)과 디코딩된 출력(Decoded Output)을 비교하면 공간적 관계(Spatial Relationship)가 관측 가능한 특성(Observable Characteristic)에 어떻게 대응하는지를 확인할 수 있다.

생성적 잠재 공간(Generative Latent Space)은 선택된 좌표 또는 보간 궤적(Interpolation Trajectory)을 따라 디코딩된 샘플(Decoded Sample)을 조사함으로써 분석할 수도 있다. 이러한 분석은 잠재 표현이 수정됨에 따라 관측 가능한 특성이 어떻게 변화하는지를 보여준다. 부드러운 전환(Smooth Transition)은 유용한 국소적 연속성(Local Continuity)을 나타낼 수 있으며, 급격한 변화(Abrupt Change)나 비현실적인 출력(Unrealistic Output)은 충분히 학습되지 않은 영역, 분포 불일치(Distributional Inconsistency), 생성 모델(Generative Model)의 한계를 드러낼 수 있다.

분리된 표현 학습(Disentangled Representation Learning)은 개별 잠재 차원(Latent Dimension)의 제어된 수정(Controlled Modification)을 통해 추가적인 시각화 기회를 제공한다. 다른 좌표를 고정된 값으로 유지하면서 하나의 좌표만 변화시키면 연구자는 특정 변수가 인식 가능한 속성(Recognizable Attribute)에 대응하는지를 조사할 수 있다. 그러나 선택된 사례에서 나타나는 외견상의 분리(Apparent Separation)가 통계적 독립성(Statistical Independence)이나 일관된 의미적 분리(Semantic Disentanglement)를 입증하는 것은 아니다.

잠재 공간 시각화는 모델 개발(Model Development) 과정에서 표현 품질(Representation Quality)을 조사하는 데 특히 유용하다. 서로 다른 학습 단계(Training Stage)에서 획득한 투영 결과를 비교하면 클래스 분리(Class Separation), 이웃 구조(Neighborhood Organization), 표현 붕괴(Representation Collapse)의 변화를 확인할 수 있다. 독립적으로 학습된 차원 축소 모델(Dimensionality Reduction Model)은 서로 호환되지 않는 좌표계(Coordinate System)를 생성할 수 있으므로 의미 있는 비교를 위해서는 일관된 데이터세트와 투영 절차(Projection Procedure)가 필요하다.

로보틱스(Robotics)와 체화 인공지능(Embodied AI)에서 잠재 공간 시각화는 센서 표현(Sensor Representation), 환경 상태(Environmental State), 움직임 패턴(Motion Pattern), 학습된 정책(Learned Policy)의 분석을 지원할 수 있다. 서로 다른 운용 조건(Operating Condition)과 관련된 표현을 조사하면 모델이 관련된 물리적 상황(Physical Situation)을 구별하는지를 확인할 수 있다. 시각화는 익숙하지 않은 관측 데이터(Unfamiliar Observation)를 식별하는 데에도 도움을 줄 수 있지만, 운용 안전성(Operational Safety)을 확보하기 위해서는 독립적인 검증(Independent Validation)이 필요하다.

오해를 유발하는 결론(Misleading Conclusion)을 줄이기 위해서는 정량적 평가(Quantitative Evaluation)를 통해 시각적 해석(Visual Interpretation)을 보완해야 한다. 이웃 관계 보존(Neighborhood Preservation), 신뢰도(Trustworthiness), 재구성 정확도(Reconstruction Accuracy), 군집화 평가 지표(Clustering Metric), 후속 예측 성능(Downstream Prediction Performance)은 표현 품질에 관한 추가적인 근거를 제공한다. 저차원 투영(Low-Dimensional Projection)은 필연적으로 일부 정보를 제거하고 거리를 왜곡할 수 있으므로 원래의 고차원 표현을 평가하는 것이 특히 중요하다.

잠재 공간 시각화를 해석할 때에는 여러 가지 한계(Limitation)를 고려해야 한다. 시각적으로 나타나는 군집(Apparent Cluster)은 실제 의미적 분리(Genuine Semantic Separation)가 아니라 투영 매개변수(Projection Parameter)에 의해 형성될 수 있으며, 서로 중첩된 그룹(Overlapping Group)도 원래의 공간에서는 구별 가능할 수 있다. 무작위 초기화(Random Initialization), 샘플링 편향(Sampling Bias), 특징 스케일링(Feature Scaling), 거리 측정 지표의 선택(Distance Metric Selection)은 결과에 상당한 영향을 미칠 수 있다. 반복 실험(Repeated Experiment)은 해석의 신뢰성(Reliability)을 향상시킨다.

잠재 공간 시각화는 궁극적으로 복잡한 내부 표현(Complex Internal Representation)과 인간의 이해(Human Understanding)를 연결하는 분석적 인터페이스(Analytical Interface)를 제공한다. 이러한 시각화의 효과는 적절한 투영 기법의 선택, 관련 관계의 보존(Preservation of Relevant Relationships), 정량적 실험(Quantitative Experiment)을 통한 시각적 관측 결과의 검증(Validation)에 의존한다. 신뢰할 수 있는 해석(Reliable Interpretation)을 위해서는 시각화가 모델 지식(Model Knowledge)에 대한 완전한 설명이 아니라 학습된 구조(Learned Structure)에 대한 근사적 표현(Approximation)이라는 사실을 인식해야 한다.

## 05.07 Latent in LLMs

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

대규모 언어 모델(Large Language Model, LLM)의 잠재 표현(Latent Representation)은 학습 데이터(Training Data)로부터 획득한 언어적 패턴(Linguistic Pattern), 의미적 관계(Semantic Relationship), 문맥 정보(Contextual Information), 기타 속성을 인코딩하는 내부 수치 구조(Internal Numerical Structure)이다. 대규모 언어 모델은 명시적인 기호적 규칙(Explicit Symbolic Rule)만을 통해 언어를 처리하는 대신, 텍스트 입력(Textual Input)을 예측(Prediction), 생성(Generation), 문맥적 해석(Contextual Interpretation)을 지원하는 고차원 표현(High-Dimensional Representation)으로 변환한다.

잠재 표현의 구성은 텍스트 입력을 토큰(Token)이라고 하는 이산적 단위(Discrete Unit)로 분할하는 토큰화(Tokenization)에서 시작된다. 각각의 토큰은 임베딩 계층(Embedding Layer)을 통해 수치 벡터(Numerical Vector)로 매핑된다. 이러한 초기 임베딩(Initial Embedding)은 후속 변환(Subsequent Transformation)의 기반을 제공하며, 모델이 텍스트 기호(Textual Symbol)를 직접 처리하는 대신 연속적인 표현 공간(Continuous Representation Space) 내부에서 언어적 단위(Linguistic Unit) 사이의 관계를 처리할 수 있도록 한다.

정적 단어 임베딩(Static Word Embedding)과 달리 대규모 언어 모델의 문맥적 표현(Contextual Representation)은 주변 정보(Surrounding Information)에 따라 변화한다. 동일한 토큰도 위치(Position), 문법적 기능(Grammatical Function), 의미적 문맥(Semantic Context)에 따라 서로 다른 내부 표현(Internal Representation)을 획득할 수 있다. 이러한 동적 변환(Dynamic Transformation)은 모델이 모호한 단어(Ambiguous Word)의 서로 다른 의미를 구별하고 고정된 토큰 임베딩(Fixed Token Embedding)으로 충분히 표현할 수 없는 관계를 포착할 수 있도록 한다.

트랜스포머 아키텍처(Transformer Architecture)는 연속적인 어텐션 메커니즘(Attention Mechanism)과 순방향 신경망 변환(Feedforward Transformation)을 통해 문맥적 잠재 표현(Contextual Latent Representation)을 구성한다. 자기 어텐션(Self-Attention)은 토큰이 시퀀스(Sequence) 내부의 접근 가능한 다른 위치로부터 정보를 통합할 수 있도록 하며, 순방향 신경망(Feedforward Network)은 그 결과로 생성된 표현을 변환한다. 여러 계층(Layer)에 걸친 반복적인 처리는 점차 문맥화된 내부 상태(Contextualized Internal State)를 생성한다.

잔차 스트림(Residual Stream)은 트랜스포머 계층 전체에 걸쳐 정보가 전달되는 공유 표현 경로(Shared Representation Pathway)를 제공한다. 어텐션 모듈(Attention Module)과 순방향 신경망은 이러한 스트림에 갱신 정보(Update)를 추가함으로써 서로 다른 계산 구성 요소(Computational Component)가 기존 표현을 수정할 수 있도록 한다. 그 결과로 생성된 은닉 상태(Hidden State)는 언어적 구조(Linguistic Structure), 문맥적 관계(Contextual Relationship), 작업 특화 패턴(Task-Specific Pattern)에 관한 중첩된 정보(Overlapping Information)를 포함할 수 있다.

잠재 표현은 모델의 서로 다른 계층에서 상이한 특성을 나타낼 수 있다. 초기 계층(Early Layer)은 어휘적 정보(Lexical Information)와 구문적 정보(Syntactic Information)를 포착할 수 있으며, 중간 계층(Intermediate Layer)과 후기 계층(Later Layer)은 더욱 복잡한 문맥적 관계와 의미적 관계를 인코딩할 수 있다. 그러나 이러한 구조적 구성은 엄격하게 계층적(Hierarchical)이거나 보편적(Universal)인 것은 아니다. 아키텍처(Architecture), 학습 목적(Training Objective), 입력 문맥(Input Context)에 따라 서로 다른 유형의 정보가 여러 계층에 걸쳐 공존할 수 있다.

언어 모델 잠재 공간(Language Model Latent Space)의 기하학적 구조(Geometry)는 학습 과정에서 획득한 통계적 관계(Statistical Relationship)를 반영한다. 서로 관련된 개념(Concept)에 대응하는 표현은 적절한 거리 측정 지표(Distance Metric)에서 유사성(Similarity)을 나타낼 수 있다. 그러나 기하학적 근접성(Geometric Proximity)이 반드시 의미적 동등성(Semantic Equivalence)이나 사실적 일관성(Factual Consistency)을 의미하는 것은 아니다. 고차원 표현은 직접적인 의미적 해석(Semantic Interpretation)을 복잡하게 만드는 여러 중첩 요인(Overlapping Factor)을 포함할 수 있다.

대규모 언어 모델의 잠재 공간 산술 연산(Latent Arithmetic)은 내부 표현에 대한 수학적 연산(Mathematical Operation)이 의미 있는 행동 변화(Behavioral Change)를 생성할 수 있는지를 조사한다. 연구자는 특정 개념, 속성(Attribute), 응답 특성(Response Characteristic)과 관련된 방향(Direction)을 추정하고 은닉 상태에 제어된 수정(Controlled Modification)을 적용할 수 있다. 이러한 개입(Intervention)은 모델의 출력(Model Output)에 영향을 미칠 수 있지만, 그 효과는 빈번하게 문맥 의존적(Context-Dependent)이며 비선형적(Nonlinear)이다.

언어 모델은 분산되고 중첩된 표현(Distributed and Overlapping Representation)을 통해 정보를 인코딩하는 경우가 많기 때문에 표현 분리(Disentanglement)는 중요한 과제로 남아 있다. 개별 뉴런(Neuron)이나 차원(Dimension)은 서로 관련이 없는 여러 개념에 반응할 수 있으며, 이러한 현상은 다의성(Polysemanticity)과 관련된다. 중첩(Superposition)은 모델이 제한된 수의 가용 차원(Available Dimension)을 활용하여 다수의 특징(Feature)을 표현할 수 있는 방식에 대한 이론적 설명(Theoretical Explanation)을 제공한다.

희소 오토인코더(Sparse Autoencoder, SAE)는 언어 모델 표현의 내부 구조(Internal Structure)를 조사하기 위한 접근 방식을 제공한다. 이러한 모델은 희소하게 활성화되는 더 많은 특징(Sparsely Activated Feature)을 통해 은닉 활성화(Hidden Activation)를 재구성함으로써 더욱 해석 가능한 구성 요소(Interpretable Component)를 식별하고자 한다. 개별 특징은 인식 가능한 개념(Recognizable Concept)에 대응할 수 있지만, 그 해석(Interpretation), 완전성(Completeness), 인과적 중요성(Causal Significance)에 대해서는 추가적인 실험적 검증(Experimental Validation)이 필요하다.

프로빙 기법(Probing Method)은 보조 예측 모델(Auxiliary Predictive Model)을 활용하여 잠재 표현으로부터 특정 정보를 추출할 수 있는지를 조사한다. 프로브(Probe)는 은닉 상태가 문법적 구조(Grammatical Structure), 의미적 범주(Semantic Category), 사실적 관계(Factual Relationship)에 관한 정보를 포함하는지를 분석할 수 있다. 그러나 성공적인 정보 추출(Information Extraction)이 언어 모델이 예측이나 생성된 응답(Generated Response)을 산출할 때 해당 정보를 실제로 활용한다는 사실을 입증하는 것은 아니다.

기계론적 해석 가능성(Mechanistic Interpretability)은 내부 표현과 계산 구성 요소가 모델의 행동(Model Behavior)에 어떻게 기여하는지를 조사한다. 활성화 패칭(Activation Patching), 인과적 개입(Causal Intervention), 회로 분석(Circuit Analysis)과 같은 기법은 선택된 은닉 상태를 수정했을 때 발생하는 효과를 분석한다. 이러한 접근 방식은 시각화(Visualization)나 상관관계(Correlation) 분석만을 수행하는 것보다 기능적 관계(Functional Relationship)에 관한 더욱 강력한 근거를 제공할 수 있지만, 포괄적인 설명(Comprehensive Explanation)을 구축하는 것은 여전히 어렵다.

자기회귀 생성(Autoregressive Generation) 과정에서는 추가적인 토큰을 사용할 수 있게 됨에 따라 잠재 표현이 반복적으로 계산되고 변환된다. 예측 위치(Prediction Position)의 최종 은닉 표현(Final Hidden Representation)은 어휘 로짓(Vocabulary Logit)으로 매핑되며, 이는 가능한 다음 토큰(Next Token)에 대한 확률 분포(Probability Distribution)를 결정한다. 따라서 내부 표현은 명시적인 기호적 지식 데이터베이스(Explicit Symbolic Knowledge Database)를 구성하지 않으면서 문맥 처리(Contextual Processing)와 관측 가능한 언어 생성(Observable Language Generation)을 연결한다.

멀티모달 언어 모델(Multimodal Language Model)은 이미지(Image), 오디오(Audio), 비디오(Video), 기타 감각 입력(Sensory Input)으로부터 획득한 정보를 통합함으로써 잠재 표현 학습(Latent Representation Learning)을 확장한다. 양식 특화 인코더(Modality-Specific Encoder)와 투영 메커니즘(Projection Mechanism)은 이질적인 관측 데이터(Heterogeneous Observation)를 언어 처리 구성 요소(Language-Processing Component)가 활용할 수 있는 표현으로 변환한다. 서로 다른 데이터 양식 사이의 효과적인 정렬(Alignment)은 문맥적 해석, 교차 양식 추론(Cross-Modal Reasoning), 통합 생성(Integrated Generation)을 지원한다.

로보틱스(Robotics)와 체화 인공지능(Embodied AI)에서 언어 모델의 잠재 표현은 작업 해석(Task Interpretation), 환경 이해(Environmental Understanding), 상위 수준 계획(High-Level Planning)에 기여할 수 있다. 언어적 표현(Linguistic Representation)을 시각적 관측 데이터(Visual Observation), 물리적 상태 추정값(Physical State Estimate), 행동 표현(Action Representation)과 결합하면 실제 환경에 더욱 근거한 의사결정(Grounded Decision-Making)을 지원할 수 있다. 그러나 언어적 정합성(Linguistic Coherence)만으로 물리적 실현 가능성(Physical Feasibility), 정확한 인식(Accurate Perception), 안전한 실행(Safe Execution)을 보장할 수는 없다.

대규모 언어 모델의 잠재 표현은 궁극적으로 언어적 입력(Linguistic Input)을 문맥에 민감한 예측(Context-Sensitive Prediction)과 생성된 출력(Generated Output)으로 변환하기 위한 계산적 기반(Computational Foundation)을 제공한다. 이러한 표현의 효과는 표현의 기하학적 구조(Representation Geometry), 아키텍처 설계(Architectural Design), 학습 데이터(Training Data), 학습 목적(Learning Objective)에 따라 결정된다. 이러한 내부 구조를 이해하는 것은 해석 가능성(Interpretability), 제어 가능성(Controllability), 강건성(Robustness)을 향상시키고 신뢰할 수 있는 인공지능 응용(Reliable AI Application)을 구현하는 데 필수적이다.
