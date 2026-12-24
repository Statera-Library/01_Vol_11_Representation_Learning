**Volume 11. Representation Learning**

# 01. Why Representations Matter

## 01.00 From Features to Representations

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

특징(Feature)에서 표현(Representation)으로의 전환은 인공지능(Artificial Intelligence)과 머신러닝(Machine Learning)의 발전 과정에서 근본적인 변화를 의미한다. 전통적인 머신러닝 시스템은 입력 데이터의 특정 특성을 설명하기 위해 수작업으로 설계된 특징에 크게 의존한다. 표현 학습(Representation Learning)은 계산 모델(Computational Model)이 데이터로부터 의미 있는 구조를 직접 발견하도록 함으로써 이러한 접근 방식을 확장하고, 인간이 사전에 정의한 가정에 대한 의존성을 감소시킨다.

특징(Feature)은 관측 데이터(Observation)에서 추출할 수 있는 측정 가능한 속성 또는 특성이다. 전통적인 머신러닝에서 특징은 통계적 측정값(Statistical Measurement), 기하학적 속성(Geometric Property), 주파수 성분(Frequency Component), 텍스트 패턴(Textual Pattern) 또는 도메인별 속성(Domain-specific Attribute)을 포함할 수 있다. 이러한 특징은 원시 관측 데이터를 학습 알고리즘이 처리할 수 있는 수치적 입력(Numerical Input)으로 변환한다. 특징의 효과는 대상 문제와 관련된 정보를 얼마나 정확하게 포착하는지에 따라 결정된다.

전통적인 특징 공학(Feature Engineering)은 상당한 수준의 도메인 지식(Domain Knowledge)과 인간의 개입을 필요로 한다. 엔지니어는 어떤 특성이 중요한지 판단하고, 적절한 특징 추출(Feature Extraction) 방법을 설계하며, 실험을 통해 그 효과를 평가해야 한다. 수작업 특징(Handcrafted Feature)은 구조화된 환경(Structured Environment)에서 매우 우수한 성능을 발휘할 수 있지만, 데이터가 복잡해지거나 이질적인 특성을 가지거나 환경 변화의 영향을 받는 경우에는 적용 가능성이 감소하는 경우가 많다.

표현 학습(Representation Learning)은 모델이 원시 관측 데이터를 유용한 내부 구조(Internal Structure)로 변환하는 방법을 자동으로 학습하는 보다 유연한 패러다임(Paradigm)을 도입한다. 학습 알고리즘은 사전에 정의된 속성에만 의존하는 대신 학습 목적(Training Objective)을 지원하는 패턴의 조합을 발견한다. 이러한 학습된 표현(Learned Representation)은 수작업으로 정의하기 어려운 통계적 의존성(Statistical Dependency), 의미적 관계(Semantic Relationship), 구조적 속성(Structural Property)을 포착할 수 있다.

표현(Representation)은 반드시 개별적으로 관측 가능한 속성을 직접 설명하는 형태일 필요는 없다. 표현은 입력에 관한 의미 있는 정보를 집합적으로 인코딩(Encoding)하는 분산된 수치 값의 집합으로 구성될 수 있다. 예를 들어, 이미지 표현(Image Representation)은 각각의 개별 차원에 사전에 정의된 의미를 부여하지 않더라도 객체의 정체성(Object Identity), 형태(Shape), 질감(Texture), 공간적 관계(Spatial Relationship), 문맥 정보(Contextual Information)를 동시에 포착할 수 있다.

원시 데이터(Raw Data)에서 표현으로의 변환은 원래의 관측 공간(Observation Space)에서 학습된 특징 공간(Learned Feature Space)으로의 매핑(Mapping)으로 이해할 수 있다. 원래의 공간은 픽셀 강도(Pixel Intensity), 오디오 샘플(Audio Sample), 센서 측정값(Sensor Reading)과 같이 직접 측정할 수 있는 정보를 포함한다. 학습된 공간은 학습 과정에서 발견된 패턴에 따라 이러한 정보를 재구성하며, 이를 통해 중요한 관계를 후속 계산 연산(Computational Operation)에서 더욱 쉽게 활용할 수 있도록 한다.

표현 학습의 주요 동기 중 하나는 고차원 데이터(High-dimensional Data)의 복잡성이다. 이미지, 비디오, 자연어(Natural Language), 멀티모달 센서 관측 데이터(Multimodal Sensor Observation)는 복잡한 상호 의존성을 가진 수많은 변수를 포함한다. 이러한 변수를 직접 처리하려면 상당한 계산 자원(Computational Resource)과 학습 데이터(Training Data)가 필요할 수 있다. 적절한 표현은 반드시 차원의 수를 감소시키지 않더라도 데이터의 내재적 구조(Underlying Structure)를 드러내고 후속 학습(Downstream Learning)의 복잡성을 감소시킬 수 있다.

정보 압축(Information Compression)은 표현 학습의 또 다른 중요한 측면이다. 원시 관측 데이터에는 중복 측정값(Redundant Measurement), 관련성이 낮은 변동(Irrelevant Variation), 환경적 잡음(Environmental Noise)이 포함되는 경우가 많다. 유용한 표현은 특정 목적에 필요한 정보를 선택적으로 보존하면서 상대적으로 관련성이 낮은 세부 정보를 억제한다. 그러나 과도한 압축은 중요한 특성을 제거할 수 있으므로 표현의 간결성(Compactness)과 정보 보존(Information Preservation) 사이의 균형이 필수적이다.

표현의 품질(Representation Quality)은 해당 표현이 목표 작업(Intended Task)과 어떠한 관계를 가지는지에 따라 결정된다. 객체 분류(Object Classification)를 위해 설계된 표현은 객체의 정확한 위치에 관한 정보를 억제할 수 있지만, 로봇 조작(Robotic Manipulation)을 위해 설계된 표현은 정밀한 공간적 관계를 보존해야 한다. 따라서 표현 학습은 단순한 정보 감소(Information Reduction)가 아니라 계산적 요구사항(Computational Requirement)과 운영적 요구사항(Operational Requirement)에 따라 정보를 조직화하는 과정으로 이해해야 한다.

불변성(Invariance)과 등변성(Equivariance)은 학습된 정보를 조직화하는 데 중요한 원리를 제공한다. 불변성은 관측 데이터의 의미를 변화시키지 않아야 하는 변환이 발생하더라도 표현이 상대적으로 안정적인 상태를 유지하도록 한다. 등변성은 입력에 특정 변환이 발생할 때 표현도 이에 대응하여 예측 가능한 방식으로 변화하도록 한다. 이러한 속성은 학습 시스템이 운영 환경에서 발생하는 관련성 없는 변동과 의미 있는 변화(Meaningful Change)를 구분하도록 지원한다.

일반화(Generalization)는 표현의 품질과 밀접하게 연결되어 있다. 모델이 피상적 상관관계(Superficial Correlation)를 암기하는 대신 의미 있는 구조를 포착하면 이전에 관측하지 못한 데이터에서도 더욱 신뢰성 있는 성능을 발휘할 수 있다. 효과적인 표현은 특정 학습 샘플에 대한 의존성을 감소시키고 변화하는 조건에서도 인식(Recognition)이 가능하도록 지원한다. 그러나 학습된 표현이 자동으로 일반화를 보장하는 것은 아니며, 특히 학습 데이터에 체계적 편향(Systematic Bias)이 포함된 경우에는 더욱 그러하다.

심층 신경망(Deep Neural Network)은 계층적 표현(Hierarchical Representation)을 구성하기 위한 강력한 메커니즘(Mechanism)을 제공한다. 초기 계층(Early Layer)은 상대적으로 단순한 패턴을 포착하는 경우가 많으며, 후속 계층(Subsequent Layer)은 이러한 패턴을 결합하여 점차 추상화된 구조를 형성한다. 컴퓨터 비전(Computer Vision)에서는 이러한 발전 과정이 경계선(Edge)과 질감(Texture)에서 객체 구성 요소(Object Component)와 의미적 개념(Semantic Concept)으로 확장될 수 있다. 이러한 계층적 변환(Hierarchical Transformation)은 연속적인 계산 단계를 통해 복잡한 관계가 형성되도록 한다.

표현은 임베딩(Embedding), 거리 척도 학습(Metric Learning), 오토인코더(Autoencoder), 잠재 공간(Latent Space)의 기반을 형성한다. 임베딩은 수치적 공간(Numerical Space) 내에서 정보를 조직화하며, 거리 척도 학습은 의미 있는 유사성(Similarity)에 따라 관측 데이터 사이의 관계를 형성한다. 오토인코더는 재구성 목적(Reconstruction Objective)을 통해 내부 표현(Internal Representation)을 발견하며, 잠재 공간은 데이터의 내재적 변동을 탐색(Exploration), 조작(Manipulation) 또는 생성(Generation)할 수 있는 구조화된 영역을 제공한다.

학습된 표현은 전이 학습(Transfer Learning)과 자기지도 학습(Self-supervised Learning)을 통해 개별 작업의 범위를 넘어 확장될 수 있다. 충분히 다양한 데이터로 학습된 모델은 여러 후속 응용 작업(Downstream Application)을 지원하는 재사용 가능한 구조(Reusable Structure)를 획득할 수 있다. 자기지도 학습 목적(Self-supervised Objective)은 대규모 수작업 데이터 주석(Manual Annotation) 없이도 표현을 발견할 수 있도록 한다. 이러한 역량은 표현 학습을 현대적인 기반 모델(Foundation Model)과 확장 가능한 인공지능 시스템(Scalable AI System)의 핵심 구성 요소로 자리 잡게 한다.

궁극적으로 특징에서 표현으로의 전환은 인공지능 공학(AI Engineering)의 역할을 모든 관련 특성을 수작업으로 정의하는 방식에서 효과적인 학습 환경(Learning Environment)을 설계하는 방식으로 변화시킨다. 엔지니어는 데이터 품질(Data Quality), 모델 아키텍처(Model Architecture), 학습 목적(Training Objective), 표현 기하학(Representation Geometry), 평가 방법(Evaluation Method)을 종합적으로 고려해야 한다. 따라서 정보가 어떻게 인코딩되고, 보존되며, 변환되고, 재사용되는지를 이해하는 것은 적응 가능하고 신뢰성 있는 지능형 시스템(Intelligent System)을 구축하기 위한 근본적인 기반이 된다.

## 01.01 Handcrafted vs Learned Features

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

수작업 특징(Handcrafted Feature)과 학습된 특징(Learned Feature)은 원시 데이터(Raw Data)를 머신러닝(Machine Learning)에 필요한 의미 있는 정보로 변환하는 두 가지 근본적인 접근 방식이다. 수작업 특징은 인간 전문가가 도메인 지식(Domain Knowledge), 수학적 원리(Mathematical Principle), 응용 요구사항(Application Requirement)에 따라 명시적으로 설계한다. 학습된 특징은 계산적 최적화(Computational Optimization)를 통해 자동으로 발견되며, 모델이 학습 데이터(Training Data) 내에서 유용한 패턴과 관계를 식별할 수 있도록 한다.

전통적인 머신러닝에서 특징 추출(Feature Extraction)은 일반적으로 모델 학습(Model Training)과 분리되어 있다. 엔지니어는 먼저 입력 데이터(Input Data)의 특성을 분석하고, 측정 가능한 속성 중 어떤 것이 목표 작업(Target Task)과 관련되는지 판단한다. 이러한 속성은 분류(Classification), 회귀(Regression), 군집화(Clustering) 알고리즘의 입력으로 사용되는 수치적 특징 벡터(Numerical Feature Vector)로 변환된다. 학습 알고리즘은 주로 인간 설계자가 구축한 특징 공간(Feature Space) 내에서 작동한다.

수작업 특징은 전통적인 컴퓨터 비전(Classical Computer Vision)에서 중요한 역할을 수행해 왔다. 경계선 검출기(Edge Detector), 색상 히스토그램(Color Histogram), 크기 불변 특징 변환(Scale-Invariant Feature Transform, SIFT), 방향성 그래디언트 히스토그램(Histogram of Oriented Gradients, HOG)은 이미지에서 사전에 정의된 시각적 특성을 추출한다. 이러한 방법은 수학적 연산을 통해 국소 구조(Local Structure), 질감(Texture), 방향(Orientation), 기하학적 패턴(Geometric Pattern)을 설명하며, 대규모 신경망 학습 없이도 시각적 인식(Visual Recognition)을 가능하게 한다.

신호 처리(Signal Processing)와 산업 응용(Industrial Application)에서 수작업 특징은 평균(Mean), 분산(Variance), 표준편차(Standard Deviation), 제곱평균제곱근(Root Mean Square, RMS), 최대 진폭(Peak Amplitude)과 같은 통계적 측정값을 포함하는 경우가 많다. 푸리에 변환(Fourier Transform)과 시간-주파수 분석(Time-Frequency Analysis)을 통해 획득한 주파수 영역 특징(Frequency-domain Feature)은 주기적 동작(Periodic Behavior)과 비정상적인 운영 상태(Abnormal Operating Condition)를 발견할 수 있도록 한다. 이러한 표현은 물리적 메커니즘과 측정 특성이 충분히 이해된 환경에서 특히 유용하다.

수작업 특징의 주요 장점은 해석 가능성(Interpretability)이다. 각 특징은 의도적으로 설계되기 때문에 엔지니어는 해당 특징의 물리적 또는 통계적 의미를 설명하고 시스템 동작(System Behavior)과의 관계를 이해할 수 있는 경우가 많다. 이러한 투명성(Transparency)은 디버깅(Debugging), 검증(Validation), 고장 진단(Fault Diagnosis), 규제 준수(Regulatory Compliance)를 지원한다. 또한 수작업 특징은 학습 데이터셋과 계산 자원(Computational Resource)이 제한적인 상황에서도 효과적인 해결책을 제공할 수 있다.

그러나 수작업 특징은 설계 과정에서 설정된 가정(Assumption)에 의해 제한된다. 인간 전문가는 여러 입력 변수에 걸쳐 분산된 미세한 의존성(Subtle Dependency), 비선형 상호작용(Nonlinear Interaction), 복잡한 패턴을 간과할 수 있다. 특정 환경에 최적화된 특징은 조명 조건(Lighting Condition), 센서 구성(Sensor Configuration), 작동 온도(Operating Temperature), 데이터 분포(Data Distribution)가 변화하면 신뢰성이 저하될 수 있다. 이러한 특징을 유지하고 관리하기 위해서는 반복적인 엔지니어링 작업이 필요할 수 있다.

학습된 특징은 모델이 데이터로부터 내부 표현(Internal Representation)을 직접 최적화하도록 함으로써 이러한 한계를 해결한다. 엔지니어는 모든 관련 특성을 수작업으로 정의하는 대신 모델 아키텍처(Model Architecture), 학습 목적(Training Objective), 최적화 절차(Optimization Procedure)를 정의한다. 학습 과정에서 모델 매개변수(Model Parameter)는 선택된 목적을 개선하는 표현을 생성하도록 조정되며, 이를 통해 인간 설계자가 예상하지 못했던 유용한 정보 패턴을 발견할 수 있다.

심층 신경망(Deep Neural Network)은 연속적인 계산 계층(Computational Layer)을 통해 계층적 특징(Hierarchical Feature)을 학습하는 데 특히 효과적이다. 합성곱 신경망(Convolutional Neural Network, CNN)에서 초기 계층(Early Layer)은 주로 경계선, 질감, 국소 패턴에 반응하며, 심층 계층(Deeper Layer)은 이러한 반응을 결합하여 더욱 복잡한 구조를 형성한다. 이러한 계층적 조직화(Hierarchical Organization)는 모델이 인식(Recognition), 분류(Classification), 기타 후속 작업(Downstream Task)을 지원하는 점차 추상화된 표현을 개발할 수 있도록 한다.

학습된 특징은 수작업으로 주석이 지정된 데이터셋을 사용하는 지도 학습(Supervised Learning)에만 국한되지 않는다. 비지도 학습(Unsupervised Learning)과 자기지도 학습(Self-supervised Learning)은 재구성(Reconstruction), 예측(Prediction), 대조 학습 목적(Contrastive Objective), 마스킹 모델링(Masked Modeling)을 통해 표현을 발견할 수 있다. 이러한 접근 방식은 데이터 자체에 존재하는 구조적 관계(Structural Relationship)를 활용하여 모델이 대규모 비라벨링 관측 데이터(Unlabeled Observation)에서 유용한 정보를 획득하도록 하며, 데이터 주석에 대한 요구사항을 감소시킬 수 있다.

또 다른 중요한 차이점은 특징 추출과 작업 최적화(Task Optimization) 사이의 관계에 있다. 수작업 특징은 일반적으로 학습 알고리즘이 훈련되기 전에 정의되는 반면, 학습된 특징은 후속 예측 구성 요소(Downstream Prediction Component)와 함께 공동으로 최적화될 수 있다. 종단 간 학습(End-to-End Learning)은 작업별 손실 함수(Task-specific Loss Function)에서 발생하는 그래디언트(Gradient)가 이전 표현 계층(Representation Layer)에 영향을 미치도록 하여 추출된 정보와 목표 계산 목적(Computational Objective) 사이의 정합성을 향상시킨다.

학습된 특징은 고차원 데이터(High-dimensional Data)와 멀티모달 데이터(Multimodal Data)를 처리할 때 더욱 높은 유연성(Flexibility)을 제공할 수 있다. 이미지, 자연어(Natural Language), 오디오 신호(Audio Signal), 로봇 센서 측정값(Robotic Sensor Measurement)은 고정된 수학적 규칙으로 설명하기 어려운 복잡한 관계를 포함한다. 신경망(Neural Network)은 이러한 이질적 입력(Heterogeneous Input)을 관련 의존성을 포착하고 서로 다른 데이터 양식(Modality) 사이의 정보 통합(Information Integration)을 지원하는 구조화된 표현(Structured Representation)으로 변환할 수 있다.

이러한 장점에도 불구하고 학습된 특징은 상당한 도전 과제(Challenge)를 수반한다. 내부 차원(Internal Dimension)은 명시적인 의미적 해석(Semantic Interpretation)이 부족한 경우가 많아 어떤 정보가 예측에 영향을 미치는지 정확하게 판단하기 어렵다. 학습된 표현은 바람직하지 않은 상관관계(Undesirable Correlation), 데이터셋 편향(Dataset Bias), 환경에 의존하는 지름길 패턴(Environmental Shortcut)을 포착할 수도 있다. 따라서 높은 학습 정확도(Training Accuracy)가 반드시 모델이 신뢰성 있고 일반화 가능한 특성을 발견했다는 것을 의미하지는 않는다.

학습된 특징의 계산 요구사항(Computational Requirement)은 모델 아키텍처, 데이터셋 규모(Dataset Size), 학습 목적에 따라 달라진다. 대규모 신경망은 학습 과정에서 상당한 처리 능력(Processing Power), 메모리 용량(Memory Capacity), 에너지 소비(Energy Consumption)를 요구할 수 있다. 수작업 특징은 자원이 제한된 환경(Resource-constrained Environment)에서 더욱 경제적일 수 있지만, 일부 전통적인 특징 추출 알고리즘 역시 높은 계산 비용을 요구한다. 따라서 배포(Deployment)에 관한 의사결정에서는 학습 비용(Training Cost)과 추론 비용(Inference Cost)을 모두 고려해야 한다.

수작업 특징과 학습된 특징은 상호 배타적(Mutually Exclusive)이지 않다. 하이브리드 접근 방식(Hybrid Approach)은 도메인별 측정값(Domain-specific Measurement)과 신경망 표현(Neural Representation)을 결합하여 상호 보완적인 장점을 활용할 수 있다. 산업 예지보전(Industrial Predictive Maintenance)에서는 물리적으로 의미 있는 진동 지표(Vibration Indicator)를 학습된 시간적 특징(Learned Temporal Feature)과 통합할 수 있다. 로보틱스(Robotics)에서는 기하학적 기술자(Geometric Descriptor)와 센서 측정값이 신경망 기반 인식 모델(Neural Perception Model)을 보완하여 강건성(Robustness)과 운영 신뢰성(Operational Reliability)을 향상시킬 수 있다.

이러한 접근 방식을 평가하려면 예측 성능(Predictive Performance), 일반화(Generalization), 해석 가능성(Interpretability), 계산 효율성(Computational Efficiency), 환경적 강건성(Environmental Robustness)을 종합적으로 고려해야 한다. 비교 과정에서는 일관된 데이터셋, 검증 절차(Validation Procedure), 후속 작업 목적(Downstream Objective)을 사용해야 한다. 또한 특징의 품질(Feature Quality)은 시각화(Visualization), 제거 실험(Ablation Study), 전이 학습 실험(Transfer Learning Experiment), 민감도 분석(Sensitivity Analysis)을 통해 조사할 수 있으며, 이를 통해 변화하는 조건에서도 어떤 표현이 유용한 정보를 유지하는지 판단할 수 있다.

수작업 특징에서 학습된 특징으로의 발전은 수작업으로 정의된 지식(Manually Specified Knowledge)에서 데이터 기반 표현 발견(Data-driven Representation Discovery)으로의 광범위한 전환을 반영한다. 그럼에도 불구하고 도메인 전문 지식(Domain Expertise)은 의미 있는 학습 목적을 선택하고, 신뢰성 있는 데이터셋을 설계하며, 물리적 제약조건(Physical Constraint)을 반영하고, 모델 동작(Model Behavior)을 검증하는 데 여전히 필수적이다. 효과적인 인공지능 공학(AI Engineering)은 각각의 지능형 시스템(Intelligent System)이 요구하는 실제 요구사항에 따라 적절한 특징 추출 전략(Feature Extraction Strategy)을 선택하거나 결합하는 데 달려 있다.

## 01.02 High Dimensional Data

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

고차원 데이터(High-dimensional Data)는 많은 수의 변수(Variable), 속성(Attribute) 또는 수치적 구성 요소(Numerical Component)로 설명되는 관측 데이터를 의미한다. 현대 인공지능(Artificial Intelligence)에서 이러한 데이터는 일반적으로 이미지, 비디오, 자연어(Natural Language), 유전체 서열(Genomic Sequence), 복잡한 센서 시스템(Sensor System)에서 생성된다. 높은 차원성(High Dimensionality)은 상세한 정보를 포착할 기회를 제공하지만, 머신러닝 알고리즘에 상당한 수학적, 계산적, 통계적 도전 과제를 발생시키기도 한다.

데이터셋의 차원성(Dimensionality)은 원래의 특징 공간(Feature Space)에서 각각의 관측 데이터를 설명하는 데 필요한 좌표(Coordinate)의 수를 나타낸다. 256×256 픽셀 해상도의 회색조 이미지(Grayscale Image)는 65,536개의 수치적 구성 요소를 포함하며, 동일한 해상도의 RGB 이미지는 196,608개의 구성 요소를 포함한다. 관측 데이터가 시간적 시퀀스(Temporal Sequence) 또는 다중 센싱 양식(Multiple Sensing Modalities)을 포함하면 차원성이 크게 증가하여 직접적인 데이터 처리(Data Processing)가 점차 어려워진다.

고차원 데이터와 관련된 근본적인 도전 과제 중 하나는 차원의 저주(Curse of Dimensionality)이다. 차원의 수가 증가함에 따라 각 차원에서 일정한 해상도를 유지할 경우 해당 특징 공간의 부피(Volume)는 기하급수적으로 증가한다. 결과적으로 공간의 크기에 비해 가용 관측 데이터가 점차 희소(Sparse)해지며, 머신러닝 알고리즘이 확률 분포(Probability Distribution)를 추정하고 신뢰성 있는 통계적 관계(Statistical Relationship)를 발견하기 어려워진다.

데이터 희소성(Data Sparsity)은 거리 기반 머신러닝 알고리즘(Distance-based Machine Learning Algorithm)에 상당한 영향을 미친다. 많은 고차원 공간(High-dimensional Space), 특히 다수의 독립 변수(Independent Variable) 또는 약한 상관관계를 가진 변수를 포함하는 공간에서는 거리 사이의 상대적 차이가 감소할 수 있다. 거리 집중 현상(Distance Concentration)이라고 알려진 이러한 현상은 전통적인 유사도 측정(Similarity Measure)의 효과를 감소시키며, 최근접 이웃 분류(Nearest-neighbor Classification), 군집화(Clustering), 정보 검색(Information Retrieval) 시스템의 성능을 저하시킬 수 있다.

고차원 데이터는 학습 문제의 복잡성에 비해 가용 관측 데이터의 수가 충분하지 않을 경우 과적합(Overfitting)의 위험도 증가시킨다. 모델은 의미 있는 관계를 발견하는 대신 우연한 상관관계(Accidental Correlation)를 식별하거나 관련성이 낮은 패턴을 암기할 수 있다. 따라서 적절한 정규화(Regularization), 특징 선택(Feature Selection) 또는 표현 학습(Representation Learning) 없이 차원성을 증가시키면 학습 정확도(Training Accuracy)가 향상되더라도 일반화 성능(Generalization Performance)은 저하될 수 있다.

고차원 관측 데이터는 외형적인 복잡성에도 불구하고 변수 사이에 상당한 중복성(Redundancy)과 의존성(Dependency)을 포함하는 경우가 많다. 이미지에서 인접한 픽셀은 강한 공간적 상관관계(Spatial Correlation)를 나타내는 경우가 많으며, 연속적인 센서 측정값은 시간적 관계(Temporal Relationship)를 공유할 수 있다. 이러한 의존성은 내재된 정보(Underlying Information)의 유효 차원성(Effective Dimensionality)이 원래 관측 공간(Observation Space)의 차원성보다 상당히 낮을 수 있음을 시사한다.

내재 차원성(Intrinsic Dimensionality)의 개념은 데이터셋의 내재적 구조(Underlying Structure)를 설명하는 데 필요한 독립적인 자유도(Degree of Freedom)의 수를 나타낸다. 다양체 가설(Manifold Hypothesis)에 따르면 자연적으로 발생하는 많은 관측 데이터는 고차원 공간에 내장된 저차원 다양체(Low-dimensional Manifold) 주변의 영역에 분포한다. 표현 학습은 이러한 내재적 구조를 발견하고 의미 있는 계산 연산(Computational Operation)을 용이하게 수행할 수 있는 형태로 표현하고자 한다.

차원 축소(Dimensionality Reduction)는 고차원 데이터의 복잡성을 해결하기 위한 체계적인 접근 방식을 제공한다. 주성분 분석(Principal Component Analysis, PCA)은 상당한 분산(Variance)을 포착하는 선형 방향(Linear Direction)을 식별하며, 비선형 방법(Nonlinear Method)은 더욱 복잡한 관계를 발견할 수 있다. 그러나 상대적으로 낮은 통계적 분산을 포함하는 방향에도 중요한 판별적 특성(Discriminative Characteristic)이나 운영적 특성(Operational Characteristic)이 인코딩되어 있을 수 있으므로, 차원 축소는 목표 작업과 관련된 정보를 보존해야 한다.

표현 학습(Representation Learning)은 특정 학습 목적(Learning Objective)에 따라 변환(Transformation)을 최적화함으로써 전통적인 차원 축소의 개념을 확장한다. 신경망(Neural Network)은 고차원 관측 데이터를 구조화된 특징 공간(Structured Feature Space)으로 재구성하는 비선형 매핑(Nonlinear Mapping)을 발견할 수 있다. 이러한 표현은 관련 패턴에 더욱 쉽게 접근할 수 있도록 하고 후속 학습 과정(Downstream Learning Process)의 효과를 향상시킨다면 원래 입력보다 더 적거나, 동일하거나, 심지어 더 많은 차원을 가질 수도 있다.

심층 신경망(Deep Neural Network)은 계층적 특징 추출(Hierarchical Feature Extraction)과 아키텍처의 귀납적 편향(Architectural Inductive Bias)을 통해 고차원 데이터의 복잡성을 해결한다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 국소성(Spatial Locality)과 매개변수 공유(Parameter Sharing)를 활용하며, 트랜스포머 아키텍처(Transformer Architecture)는 어텐션 메커니즘(Attention Mechanism)을 통해 입력 요소 사이의 관계를 모델링한다. 이러한 아키텍처 원리는 입력 변수 사이의 가능한 모든 상호작용을 개별적으로 정의하거나 학습하지 않고도 복잡한 정보를 조직화할 수 있도록 한다.

고차원 표현(High-dimensional Representation)은 정보 압축(Information Compression)과 의미적 추상화(Semantic Abstraction)에 관한 중요한 고려사항도 제시한다. 효과적인 정보 압축은 예측(Prediction), 인식(Recognition), 의사결정(Decision-making)에 필요한 특성을 유지하면서 불필요한 중복성을 제거한다. 의미적 추상화는 저수준 측정값(Low-level Measurement)을 고수준 개념(High-level Concept)으로 재구성하여 지능형 시스템이 원래의 모든 수치적 구성 요소를 개별적으로 처리하는 대신 의미 있는 구조를 기반으로 작동할 수 있도록 한다.

산업 인공지능(Industrial AI)과 로보틱스(Robotics)에서 고차원 데이터는 카메라 이미지(Camera Image), 라이다 포인트 클라우드(LiDAR Point Cloud), 레이더 측정값(Radar Measurement), 관성 신호(Inertial Signal), 과거 운영 기록(Historical Operating Record)을 결합하는 경우가 많다. 이러한 이질적 관측 데이터(Heterogeneous Observation)를 직접 처리하면 상당한 계산 및 메모리 요구사항(Computational and Memory Requirement)이 발생할 수 있다. 학습된 표현(Learned Representation)은 관련 정보를 더욱 관리하기 쉬운 계산 구조(Computational Structure)로 인코딩함으로써 센서 융합(Sensor Fusion), 환경 인식(Environmental Perception), 이상 탐지(Anomaly Detection), 자율 의사결정(Autonomous Decision-making)을 지원할 수 있다.

고차원 표현의 실질적인 평가(Evaluation)는 단순히 차원 축소의 정도를 측정하는 것 이상을 요구한다. 엔지니어는 정보 보존(Information Preservation), 후속 작업 성능(Downstream Task Performance), 계산 효율성(Computational Efficiency), 강건성(Robustness), 변화하는 데이터 분포(Data Distribution)에서의 일반화 능력을 검토해야 한다. t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding, t-SNE)과 균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)과 같은 시각화 기법(Visualization Technique)은 유용한 정성적 통찰(Qualitative Insight)을 제공할 수 있지만, 저차원 투영(Low-dimensional Projection) 과정에서 원래 표현 공간에 존재하는 관계가 왜곡될 수도 있다.

궁극적으로 고차원 데이터는 표현 학습이 현대 인공지능에서 필수적인 이유를 보여준다. 표현 학습의 목적은 단순히 변수의 수를 감소시키는 것이 아니라 복잡성을 관리하면서 의미 있는 정보를 보존하는 계산 구조를 발견하는 것이다. 주변 공간 차원성(Ambient Dimensionality), 내재 차원성(Intrinsic Dimensionality), 표현 기하학(Representation Geometry), 학습 목적(Learning Objective) 사이의 관계를 이해하는 것은 효율적이고 적응 가능한 지능형 시스템(Intelligent System)을 개발하기 위한 근본적인 기반을 제공한다.

## 01.03 Information Compression

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

정보 압축(Information Compression)은 복잡한 관측 데이터를 더욱 간결하고 의미 있는 계산 구조(Computational Structure)로 변환하는 표현 학습(Representation Learning)의 근본적인 원리이다. 원시 데이터(Raw Data)는 특정 학습 목적(Learning Objective)에 거의 기여하지 않는 중복 측정값(Redundant Measurement), 관련성이 낮은 변동(Irrelevant Variation), 잡음(Noise)을 포함하는 경우가 많다. 정보 압축은 중요한 정보를 선택적으로 보존함으로써 지능형 시스템(Intelligent System)이 복잡성을 관리하고 계산 효율성(Computational Efficiency)을 향상시킬 수 있도록 한다.

전통적인 정보 압축은 주로 저장(Storage) 또는 전송(Transmission)에 필요한 데이터의 양을 감소시키는 데 초점을 맞춘다. 무손실 압축(Lossless Compression)은 모든 원본 정보를 보존하여 정확한 재구성(Reconstruction)을 가능하게 하는 반면, 손실 압축(Lossy Compression)은 더 높은 압축성을 달성하기 위해 선택된 세부 정보를 제거한다. 표현 학습은 단순한 재구성을 넘어 예측(Prediction), 인식(Recognition), 추론(Reasoning), 의사결정(Decision-making)과 관련된 정보의 보존을 강조함으로써 이러한 원리를 확장한다.

정보 이론(Information Theory)은 엔트로피(Entropy), 상호 정보량(Mutual Information), 중복성(Redundancy)과 같은 개념을 통해 정보 압축을 이해하기 위한 수학적 기반(Mathematical Foundation)을 제공한다. 엔트로피는 확률 변수(Random Variable)와 관련된 불확실성(Uncertainty)을 정량화하며, 상호 정보량은 변수 사이의 통계적 의존성(Statistical Dependence)을 측정한다. 이러한 개념은 표현이 원래의 관측 공간(Observation Space)으로부터 전달되는 불필요한 정보를 감소시키면서 의미 있는 관계를 어떻게 보존할 수 있는지 설명하는 데 도움을 준다.

고차원 데이터(High-dimensional Data)는 개별 변수가 통계적으로 독립적이지 않기 때문에 상당한 중복성을 포함하는 경우가 많다. 이미지에서 인접한 픽셀(Adjacent Pixel)은 유사한 강도 값(Intensity Value)을 공유하는 경우가 많으며, 연속적인 센서 측정값(Sensor Measurement)은 시간적 의존성(Temporal Dependency)을 나타낸다. 정보 압축은 반복적으로 나타나는 구조(Recurring Structure)를 더욱 효율적으로 인코딩(Encoding)함으로써 이러한 관계를 활용하며, 내재된 정보(Underlying Information)를 표현하는 데 필요한 수치적 구성 요소 또는 비트(Bit)의 수를 감소시킬 수 있다.

차원 축소(Dimensionality Reduction)는 정보 압축을 위한 중요한 메커니즘(Mechanism) 중 하나이다. 주성분 분석(Principal Component Analysis, PCA)은 상관관계를 가진 변수(Correlated Variable)를 포착된 분산(Variance)의 크기에 따라 정렬된 직교 성분(Orthogonal Component)으로 변환한다. 시스템은 선택된 성분만을 유지함으로써 더 적은 차원을 사용하여 원래의 관측 데이터를 근사(Approximation)할 수 있다. 그러나 높은 통계적 분산(Statistical Variance)이 반드시 작업 관련성(Task Relevance)을 의미하는 것은 아니며, 압축 과정에서 중요한 저분산 정보(Low-variance Information)가 손실될 수 있다.

신경망(Neural Network)은 학습된 비선형 변환(Learned Nonlinear Transformation)을 통해 더욱 유연한 압축 메커니즘을 제공한다. 예를 들어, 오토인코더(Autoencoder)는 인코더(Encoder)를 사용하여 입력 데이터를 내부 표현(Internal Representation)으로 변환하고, 디코더(Decoder)를 사용하여 원래의 관측 데이터를 재구성한다. 제한된 병목 구조(Bottleneck) 또는 적절한 정규화(Regularization)는 신경망이 모든 입력 구성 요소를 단순히 복사하는 대신 유용한 정보를 보존하는 간결한 구조(Compact Structure)를 발견하도록 유도한다.

정보 병목 원리(Information Bottleneck Principle)는 작업 지향적 압축(Task-oriented Compression)에 관한 이론적 관점(Theoretical Perspective)을 제공한다. 이 원리는 원래 입력에 관한 불필요한 정보를 제한하면서 목표 변수(Target Variable)와 관련된 정보를 유지하는 표현을 찾는 것을 목적으로 한다. 이러한 정식화(Formulation)는 관측 데이터 자체를 보존하는 것과 해당 데이터의 예측적 중요성(Predictive Significance)을 보존하는 것 사이의 차이를 강조한다. 다만 복잡한 신경망에서 정보 병목 목적(Information Bottleneck Objective)을 구현하고 측정하는 것은 어려울 수 있다.

효과적인 정보 압축은 후속 작업(Downstream Task)의 요구사항에 크게 의존한다. 이미지 분류 시스템(Image Classification System)은 객체의 정체성(Object Identity)에 관한 정보를 유지하면서 배경의 세부 정보를 제거할 수 있다. 그러나 로봇 조작 시스템(Robotic Manipulation System)은 객체의 방향(Object Orientation), 공간적 관계(Spatial Relationship), 기하학적 정밀도(Geometric Precision)를 보존해야 한다. 따라서 특정 응용 분야에서 중복된 것으로 간주되는 정보가 다른 응용 분야에서는 필수적일 수 있으며, 정보 압축은 본질적으로 작업 의존적 엔지니어링 문제(Task-dependent Engineering Problem)가 된다.

의미적 압축(Semantic Compression)은 의미 있는 개념과 관계를 통해 관측 데이터를 표현함으로써 단순한 수치적 감소(Numerical Reduction)의 범위를 넘어선다. 모델은 모든 픽셀이나 센서 측정값을 유지하는 대신 객체 범주(Object Category), 환경 조건(Environmental Condition), 움직임 패턴(Motion Pattern), 문맥적 의존성(Contextual Dependency)을 인코딩할 수 있다. 이러한 추상화(Abstraction)는 표현이 목표 운영 요구사항(Operational Requirement)에 필요한 충분한 세부 정보를 보존한다는 조건에서 후속 추론과 의사결정 과정을 단순화할 수 있다.

계층적 표현 학습(Hierarchical Representation Learning)은 여러 계산 계층(Computational Layer)에 걸쳐 정보가 점진적으로 재구성되도록 한다. 신경망의 초기 계층(Early Layer)은 국소 구조(Local Structure)와 세밀한 측정값(Fine-grained Measurement)을 보존하는 경우가 많으며, 심층 계층(Deeper Layer)은 점차 추상화되고 작업 관련성이 높은 특성을 강조할 수 있다. 이러한 발전 과정은 고수준 예측(High-level Prediction)에 더욱 유용한 표현을 생성할 수 있지만, 추상화가 반드시 지속적인 차원성 감소(Dimensionality Reduction)를 의미하는 것은 아니다.

정보 압축은 관련성이 낮은 변동을 제거함으로써 모델이 피상적인 패턴(Superficial Pattern)을 암기할 가능성을 감소시킬 수 있으므로 일반화(Generalization)와 밀접한 관계를 가진다. 안정적인 특성(Stable Characteristic)을 보존하는 표현은 이전에 관측하지 못한 데이터에서도 더욱 신뢰성 있는 성능을 발휘할 수 있다. 그러나 모델이 허위 상관관계(Spurious Correlation)를 유지하거나 익숙하지 않은 환경(Unfamiliar Environment)에 적응하는 데 필요한 정보를 제거할 수도 있으므로, 정보 압축이 자동으로 일반화를 보장하는 것은 아니다.

정보 압축과 정보 보존(Information Preservation) 사이의 균형은 안전 필수 지능형 시스템(Safety-critical Intelligent System)에서 특히 중요하다. 과도한 압축(Excessive Compression)은 드물게 발생하는 이상 현상(Rare Anomaly), 미세한 환경 변화(Subtle Environmental Change), 장비 고장(Equipment Failure)과 관련된 약한 신호(Weak Signal)를 제거할 수 있다. 자율 로보틱스(Autonomous Robotics)와 산업 모니터링(Industrial Monitoring)에서 이러한 세부 정보는 신뢰성 있는 운영에 필수적일 수 있다. 따라서 압축 전략(Compression Strategy)은 평균적인 예측 성능이나 재구성 성능만을 최적화하는 대신 예외적 조건(Exceptional Condition)도 고려해야 한다.

정보 압축은 계산 자원이 제한된 환경(Resource-constrained Computing Environment)에서 효율적인 배포(Deployment)를 지원하기도 한다. 엣지 인공지능(Edge AI) 장치는 메모리 용량(Memory Capacity), 통신 대역폭(Communication Bandwidth), 에너지 소비(Energy Consumption), 추론 지연시간(Inference Latency)과 관련된 제약조건 아래에서 작동하는 경우가 많다. 간결한 표현(Compact Representation)은 로컬 처리(Local Processing)를 지원하면서 데이터 전송 및 저장 요구사항을 감소시킬 수 있다. 그러나 실제 효율성은 인코딩 비용(Encoding Cost), 수치 정밀도(Numerical Precision), 모델 아키텍처(Model Architecture), 하드웨어 구현(Hardware Implementation)에 따라 달라진다.

압축 품질(Compression Quality)을 평가하려면 재구성 오차(Reconstruction Error), 압축률(Compression Ratio), 후속 작업 성능(Downstream Task Performance), 강건성(Robustness)을 포함하는 여러 상호 보완적 측정 지표(Complementary Metric)가 필요하다. 정보 이론적 측정 지표(Information-theoretic Measure)는 입력, 표현, 목표 변수 사이의 관계에 관한 추가적인 통찰을 제공할 수 있다. 또한 평가 과정에서는 압축된 표현(Compressed Representation)이 분포 변화(Distribution Shift)와 변화하는 환경 조건에서도 드물게 발생하지만 운영상 중요한 패턴을 보존하는지 조사해야 한다.

궁극적으로 표현 학습에서 정보 압축은 단순히 데이터의 크기를 감소시키는 과정이 아니다. 정보 압축은 특정 계산 목적(Computational Objective)에 따라 어떤 정보를 보존(Preservation), 변환(Transformation), 추상화(Abstraction) 또는 제거(Discarding)해야 하는지 결정하는 체계적인 접근 방식이다. 간결성(Compactness), 정보 보존(Information Preservation), 의미적 관련성(Semantic Relevance), 운영 신뢰성(Operational Reliability) 사이의 상충관계(Trade-off)를 이해하는 것은 효율적이고 적응 가능한 지능형 시스템(Intelligent System)을 설계하기 위한 필수적인 기반을 제공한다.

## 01.04 Invariance and Equivariance

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

불변성(Invariance)과 등변성(Equivariance)은 입력 데이터의 변환(Transformation)에 대해 계산적 표현(Computational Representation)이 어떻게 반응하는지를 설명하는 표현 학습(Representation Learning)의 근본적인 원리이다. 지능형 시스템(Intelligent System)은 위치(Position), 방향(Orientation), 크기(Scale), 조명(Illumination), 환경 조건(Environmental Condition)이 변화하는 관측 데이터를 빈번하게 접한다. 어떤 변환에서 정보를 그대로 유지해야 하며 어떤 변환에서 이에 대응하는 변화가 발생해야 하는지를 이해하는 것은 의미 있고 신뢰성 있는 표현을 구축하는 데 필수적이다.

불변성(Invariance)은 입력에 특정 변환이 적용되더라도 표현이 변화하지 않는 속성을 의미한다. 표현 함수(Representation Function)가 원래의 관측 데이터와 변환된 관측 데이터에 대해 동일한 출력을 생성한다면, 해당 표현 함수는 그 변환에 대해 불변성을 가진다. 불변성은 학습 시스템(Learning System)이 목표 계산 작업(Computational Task)과 관련된 내재적 의미(Underlying Meaning) 또는 특성을 변화시키지 않는 변동(Variation)을 무시할 수 있도록 한다.

등변성(Equivariance)은 입력 데이터의 변환이 표현에 대응하는 예측 가능한 변환(Predictable Transformation)을 발생시키는 또 다른 관계를 설명한다. 등변적 표현(Equivariant Representation)은 입력의 변화와 관련된 정보를 제거하는 대신 원래의 관측 데이터와 변환된 관측 데이터 사이의 구조적 관계(Structural Relationship)를 보존한다. 이러한 속성은 공간적 정보(Spatial Information), 기하학적 정보(Geometric Information), 시간적 정보(Temporal Information)가 후속 계산 연산(Computational Operation)에서 지속적으로 활용되어야 하는 경우에 특히 중요하다.

불변성과 등변성 사이의 수학적 차이는 표현 함수(Representation Function) f와 입력 변환(Input Transformation) T를 통해 설명할 수 있다. 불변성은 f(T(x)) = f(x)를 만족해야 하는 반면, 등변성은 f(T(x)) = S(f(x))를 만족해야 하며, 여기서 S는 표현 공간(Representation Space)에서의 대응 변환(Corresponding Transformation)을 나타낸다. 따라서 불변성은 출력 변환(Output Transformation)이 항등 연산(Identity Operation)인 등변성의 특수한 경우로 해석할 수 있다.

컴퓨터 비전(Computer Vision)에서 평행이동 불변성(Translation Invariance)은 이미지 분류 시스템(Image Classification System)이 이미지 내의 위치와 관계없이 객체를 인식할 수 있도록 한다. 이미지의 중앙이나 가장자리에 나타나는 차량은 일반적으로 동일한 의미적 범주(Semantic Category)를 유지해야 한다. 반면 평행이동 등변성(Translation Equivariance)은 객체가 이동할 때 대응하는 특징 표현(Feature Representation)도 일관되게 이동하도록 요구하며, 위치 추정(Localization)과 객체 검출(Object Detection) 작업에 필요한 공간적 위치 정보를 보존한다.

합성곱 신경망(Convolutional Neural Network, CNN)은 아키텍처 수준의 평행이동 등변성(Architectural Translation Equivariance)을 보여주는 대표적인 사례이다. 합성곱 연산(Convolutional Operation)은 여러 공간적 위치에 공유 필터(Shared Filter)를 적용하여 적절한 조건에서 평행이동된 입력 패턴이 이에 대응하여 평행이동된 특징 맵(Feature Map)을 생성하도록 한다. 그러나 패딩(Padding), 경계 효과(Boundary Effect), 스트라이드 연산(Strided Operation), 다운샘플링(Downsampling)은 정확한 등변성(Exact Equivariance)을 제한할 수 있으며, 특히 변환이 신경망의 샘플링 구조(Sampling Structure)와 일치하지 않는 경우에 그러하다.

풀링(Pooling)과 전역 집계 연산(Global Aggregation Operation)은 등변적 특징 맵(Equivariant Feature Map)을 더욱 불변적인 표현으로 변환하는 데 도움을 줄 수 있다. 예를 들어, 전역 평균 풀링(Global Average Pooling, GAP)은 공간적 특징 응답(Spatial Feature Response)을 객체 위치에 상대적으로 덜 민감한 채널 수준의 값(Channel-level Value)으로 요약한다. 그러나 풀링이 임의의 변환(Arbitrary Transformation)에 대한 불변성을 자동으로 보장하는 것은 아니며, 과도한 공간적 집계(Spatial Aggregation)는 정밀한 위치 추정이나 기하학적 추론(Geometric Reasoning)에 필요한 정보를 제거할 수 있다.

회전 변환(Rotation Transformation)과 크기 변환(Scale Transformation)은 전통적인 합성곱 아키텍처(Convolutional Architecture)가 본질적으로 회전 등변성(Rotation Equivariance)이나 크기 등변성(Scale Equivariance)을 보장하지 않기 때문에 추가적인 도전 과제를 발생시킨다. 데이터 증강(Data Augmentation), 조향 가능 필터(Steerable Filter), 군 등변 신경망(Group-equivariant Neural Network), 특화된 기하학적 아키텍처(Geometric Architecture)는 이러한 한계를 해결할 수 있다. 이러한 접근 방식은 학습 데이터에서 가능한 모든 변동을 개별적으로 학습해야 하는 필요성을 감소시키면서 변환에 대한 일관된 응답(Consistent Response)을 유도하거나 강제한다.

데이터 증강(Data Augmentation)은 학습된 표현(Learned Representation)에서 근사적 불변성(Approximate Invariance)을 유도하기 위해 널리 사용되는 전략이다. 학습 관측 데이터는 적절한 목표 레이블(Target Label)을 유지하면서 자르기(Cropping), 회전(Rotation), 평행이동(Translation), 색상 조정(Color Adjustment) 또는 기타 연산을 통해 변환될 수 있다. 모델을 동등한 관측 데이터의 다양한 변형에 노출함으로써 데이터 증강은 안정적인 특성(Stable Characteristic)을 식별하도록 유도한다. 그러나 부적절한 변환은 작업 관련 정보(Task-relevant Information)를 변경하고 잘못된 지도 신호(Misleading Supervision)를 발생시킬 수 있다.

불변적 속성(Invariant Property)과 등변적 속성(Equivariant Property)의 선택은 후속 작업(Downstream Task)의 요구사항에 따라 결정되어야 한다. 객체 분류(Object Classification)는 위치와 방향에 대한 불변성으로부터 이점을 얻는 경우가 많지만, 객체 검출(Object Detection), 자세 추정(Pose Estimation), 의미론적 분할(Semantic Segmentation)은 공간적 변환(Spatial Transformation)에 대한 구조화된 응답(Structured Response)을 요구한다. 모든 기하학적 정보를 제거하는 표현은 범주 인식(Category Recognition)을 지원할 수 있지만, 정밀한 환경 이해(Environmental Understanding)가 필요한 응용 분야에는 적합하지 않을 수 있다.

로보틱스(Robotics)와 물리적 인공지능(Physical AI)에서 등변성은 지능형 에이전트(Intelligent Agent)가 기하학적 관계(Geometric Relationship)와 물리적 관계(Physical Relationship)의 지배를 받는 환경과 상호작용하기 때문에 특히 중요하다. 좌표계(Coordinate Frame), 로봇 방향(Robot Orientation), 객체 위치(Object Position)의 변화는 추정된 상태(Estimated State)와 행동(Action)에 일관된 변환을 발생시켜야 한다. 동시에 불변적 표현(Invariant Representation)은 안정적인 객체 정체성(Object Identity)이나 환경적 속성(Environmental Property)을 인코딩하여 변화하는 관측 시점(Viewpoint)과 운영 조건(Operating Condition)에서도 강건한 인식(Robust Perception)을 지원할 수 있다.

기하학적 딥러닝(Geometric Deep Learning)은 이러한 원리를 그래프(Graph), 포인트 클라우드(Point Cloud), 분자 구조(Molecular Structure), 기타 비유클리드 데이터(Non-Euclidean Data)로 확장한다. 순열 불변성(Permutation Invariance)은 그래프 수준 예측(Graph-level Prediction)이 임의의 노드 순서(Node Ordering)에 영향을 받지 않도록 하며, 순열 등변성(Permutation Equivariance)은 노드의 순서가 변경될 때 노드 수준 표현(Node-level Representation)도 일관되게 변화하도록 보장한다. 마찬가지로 회전 등변 아키텍처(Rotation-equivariant Architecture)는 3차원 환경(Three-dimensional Environment)과 과학적 모델링 응용(Scientific Modeling Application)에서 의미 있는 기하학적 관계를 보존할 수 있다.

불변성과 등변성은 학습 문제(Learning Problem)의 구조에 관한 적절한 가정을 반영함으로써 일반화(Generalization)에 기여한다. 모델이 유효한 변환 관계(Transformation Relationship)를 준수하면 동등한 관측 데이터를 인식하거나 대응하는 출력을 예측하는 데 더 적은 학습 샘플(Training Sample)이 필요할 수 있다. 그러나 잘못 부여된 불변성이나 등변성은 모델의 표현 능력(Model Expressiveness)을 제한하고 중요한 차이점을 제거할 수 있으며, 특히 가정된 대칭성(Assumed Symmetry)이 실제 운영 조건(Real Operating Condition)에서 성립하지 않는 경우에 그러하다.

이러한 속성을 평가하려면 통제된 입력 변환(Controlled Input Transformation)의 적용 전후에 모델의 응답을 비교하는 체계적인 실험(Systematic Experiment)이 필요하다. 불변성은 원래의 표현과 변환된 입력에서 얻은 표현 사이의 차이를 측정하여 평가할 수 있으며, 등변성은 변환된 출력(Transformed Output)과 변환된 입력으로부터 획득한 출력(Output)을 비교하여 평가할 수 있다. 이러한 평가에서는 학습 정확도(Training Accuracy)에만 의존하는 대신 변환의 크기(Transformation Magnitude), 수치 정밀도(Numerical Precision), 경계 조건(Boundary Condition), 후속 작업 성능(Downstream Performance)을 종합적으로 고려해야 한다.

궁극적으로 불변성과 등변성은 학습된 표현 내에서 정보를 조직화하기 위한 상호 보완적 원리(Complementary Principle)를 확립한다. 불변성은 목표 작업과 관련성이 낮은 변환의 영향을 억제하는 반면, 등변성은 예측 가능한 구조적 관계를 통해 의미 있는 변화(Meaningful Change)를 보존한다. 모델 아키텍처(Model Architecture), 학습 목적(Training Objective), 평가 절차(Evaluation Procedure)를 통해 이러한 속성 사이의 균형을 유지하는 것은 강건하고(Robust), 데이터 효율적이며(Data-efficient), 물리적으로 일관된(Physically Consistent) 지능형 시스템을 개발하기 위한 근본적인 기반을 제공한다.

## 01.05 Generalization and Representations

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

일반화(Generalization)는 학습된 모델(Trained Model)이 이전에 관측하지 못한 데이터에서도 효과적으로 작동할 수 있는 능력을 설명하는 머신러닝(Machine Learning)의 근본적인 목표이다. 지능형 시스템(Intelligent System)은 단순히 학습 샘플(Training Sample)을 암기하는 대신 원래의 학습 데이터셋(Training Dataset)을 넘어서는 상황에서도 의미를 유지하는 패턴(Pattern)과 관계(Relationship)를 발견해야 한다. 표현 학습(Representation Learning)은 원시 관측 데이터(Raw Observation)를 전이 가능하고 작업 관련성이 높은 정보를 포착하는 계산 구조(Computational Structure)로 변환함으로써 이러한 목표에 기여한다.

표현의 품질(Representation Quality)은 학습 시스템(Learning System)의 일반화 능력(Generalization Capability)에 상당한 영향을 미친다. 원시 입력 데이터(Raw Input Data)는 관련성이 낮은 변동(Irrelevant Variation), 측정 잡음(Measurement Noise), 중복 정보(Redundant Information), 우연한 상관관계(Accidental Correlation)를 포함하는 경우가 많다. 불필요한 변동을 억제하면서 의미 있는 특성(Meaningful Characteristic)을 강조하는 표현은 후속 학습 작업(Downstream Learning Task)을 단순화하고, 모델이 학습 데이터셋에만 존재하는 피상적인 패턴(Superficial Pattern)에 의존하는 경향을 감소시킬 수 있다.

과적합(Overfitting)은 모델이 새로운 데이터에도 적용되는 관계를 포착하는 대신 학습 관측 데이터에 지나치게 특화된 특성을 학습할 때 발생한다. 고차원 입력(High-dimensional Input)과 높은 표현 능력을 가진 모델(Highly Expressive Model)은 암기(Memorization)의 가능성을 증가시킬 수 있다. 표현 학습은 구조적 제약조건(Structural Constraint), 정규화(Regularization), 추상화(Abstraction)를 도입함으로써 이러한 문제를 완화할 수 있다. 그러나 이러한 메커니즘(Mechanism)이 개별적으로 성공적인 일반화를 보장하는 것은 아니다.

특징 추상화(Feature Abstraction)는 개별적인 수치적 세부 정보(Numerical Detail)가 아니라 내재적 특성(Underlying Characteristic)에 따라 관측 데이터를 조직화함으로써 일반화를 지원한다. 동일한 객체의 이미지라도 조명(Lighting), 배경(Background), 방향(Orientation), 해상도(Resolution)에서 상당한 차이를 나타낼 수 있다. 안정적인 의미적 특성(Stable Semantic Characteristic)을 포착하는 표현은 분류 시스템(Classification System)이 가능한 모든 외형(Appearance)을 명시적으로 암기하지 않고도 이러한 변동에 걸쳐 객체를 인식할 수 있도록 지원한다.

불변성(Invariance)과 등변성(Equivariance)은 다양한 변환(Transformation)에 걸쳐 일반화할 수 있는 표현을 개발하기 위한 상호 보완적 메커니즘(Complementary Mechanism)을 제공한다. 불변적 표현(Invariant Representation)은 목표 작업과 관련성이 낮은 변화를 억제하는 반면, 등변적 표현(Equivariant Representation)은 변환된 관측 데이터 사이의 예측 가능한 관계(Predictable Relationship)를 보존한다. 적절한 변환 속성(Transformation Property)을 반영하면 학습 시스템이 구조적 규칙성(Structural Regularity)을 활용할 수 있으며, 방대한 학습 데이터셋에 대한 의존성을 감소시킬 가능성이 있다.

정보 압축(Information Compression)은 표현 내부에 유지되는 불필요한 정보의 양을 제한함으로써 일반화에 기여할 수도 있다. 간결한 표현(Compact Representation)은 관련성이 낮은 세부 정보를 암기할 가능성을 감소시키고 공통된 통계적 구조(Shared Statistical Structure)의 발견을 유도할 수 있다. 그러나 과도한 압축(Excessive Compression)은 판별적 특성(Discriminative Characteristic)이나 드물게 발생하는 패턴(Rare Pattern)을 제거할 수 있다. 이는 일반화가 단순한 차원 축소(Dimensionality Reduction)가 아니라 정보의 품질(Information Quality)에 의존한다는 것을 보여준다.

표현 공간(Representation Space)의 기하학적 구조(Geometry)는 학습 시스템이 관측 데이터를 얼마나 효과적으로 구별하고 연관시킬 수 있는지에 영향을 미친다. 잘 구조화된 표현(Well-structured Representation)은 의미적으로 유사한 관측 데이터(Semantically Similar Observation)를 서로 가까운 위치에 배치하는 동시에 작업 관련 특성이 서로 다른 관측 데이터를 분리할 수 있다. 이러한 기하학적 조직화(Geometric Organization)는 결정 경계(Decision Boundary)를 단순화하고, 유사도 기반 연산(Similarity-based Operation)을 개선하며, 학습 과정에서 접하지 못한 관측 데이터에 대한 신뢰성 있는 예측을 지원할 수 있다.

계층적 표현 학습(Hierarchical Representation Learning)은 신경망(Neural Network)이 복잡한 데이터로부터 여러 수준의 추상화(Level of Abstraction)를 발견할 수 있도록 한다. 초기 계층(Early Layer)은 일반적으로 국소 패턴(Local Pattern)을 포착하는 반면, 심층 계층(Deeper Layer)은 이러한 패턴을 더욱 추상적인 의미적 구조(Semantic Structure)로 결합할 수 있다. 서로 다른 표현 수준(Level of Representation)은 서로 다른 정도의 전이 가능성(Transferability)을 나타낼 수 있으므로, 사전 학습된 모델(Pretrained Model)을 새로운 작업이나 환경에 적응시킬 때 적절한 특징 계층(Feature Layer)을 선택하는 것이 중요한 고려사항이 된다.

전이 학습(Transfer Learning)은 표현의 품질과 일반화 사이의 실질적인 관계를 보여준다. 대규모 원천 데이터셋(Source Dataset)에서 학습된 표현은 제한된 레이블 관측 데이터(Labeled Observation)를 가진 후속 작업(Downstream Task)에 유용한 기반을 제공할 수 있다. 모델은 모든 특징을 처음부터 학습하는 대신 이전에 획득한 지식(Previously Acquired Knowledge)을 재사용하고 선택된 구성 요소(Component)를 적응시킬 수 있다. 그러나 성공적인 전이는 원천 도메인(Source Domain)과 목표 도메인(Target Domain) 사이의 호환성(Compatibility)에 의존한다.

자기지도 학습(Self-supervised Learning)은 광범위한 수동 주석(Manual Annotation) 없이 일반화 가능한 표현(Generalizable Representation)을 개발하기 위한 또 다른 접근 방식을 제공한다. 레이블이 없는 관측 데이터(Unlabeled Observation)의 내재적 구조(Inherent Structure)로부터 학습 목적(Learning Objective)을 구성함으로써 모델은 의미적 관계(Semantic Relationship), 공간적 관계(Spatial Relationship), 시간적 관계(Temporal Relationship)를 발견할 수 있다. 대조 학습(Contrastive Learning), 마스킹 예측(Masked Prediction), 예측적 표현 학습(Predictive Representation Learning)은 광범위한 후속 응용 분야를 지원할 수 있는 다양한 형태의 추상화를 유도한다.

일반화는 배포 환경(Deployment Environment)이 학습 과정에서 접한 통계적 조건(Statistical Condition)과 달라질 때 특히 어려워진다. 분포 변화(Distribution Shift)는 환경 변화(Environmental Change), 센서 성능 저하(Sensor Degradation), 지리적 차이(Geographical Difference), 변화하는 운영 요구사항(Operational Requirement)으로 인해 발생할 수 있다. 안정적인 내재적 관계(Stable Underlying Relationship)에 의존하는 표현은 이러한 조건에서 강건성(Robustness)을 향상시킬 수 있는 반면, 허위 상관관계(Spurious Correlation)에 지배되는 표현은 상당한 성능 저하(Performance Degradation)를 경험할 수 있다.

산업 인공지능(Industrial AI)과 로보틱스(Robotics)에서 일반화 가능한 표현은 다양한 물리적 환경(Physical Environment)에서 작동하기 위해 필수적이다. 자율 시스템(Autonomous System)은 익숙하지 않은 객체(Unfamiliar Object), 변화하는 조명(Changing Illumination), 다양한 지형(Varying Terrain), 예상하지 못한 센서 관측 데이터(Unexpected Sensor Observation)를 해석해야 한다. 관련된 기하학적 정보(Geometric Information), 의미적 정보(Semantic Information), 시간적 정보(Temporal Information)를 보존하는 표현은 환경별 재학습(Environment-specific Retraining)의 필요성을 감소시키면서 더욱 신뢰성 있는 인식(Perception)과 의사결정(Decision-making)을 지원할 수 있다.

표현의 일반화 성능(Representation Generalization)을 평가하려면 무작위로 선택된 테스트 관측 데이터(Test Observation)에 대한 정확도(Accuracy)를 측정하는 것 이상이 필요하다. 교차 도메인 평가(Cross-domain Evaluation), 시간적 검증(Temporal Validation), 통제된 분포 변화(Controlled Distribution Shift), 후속 작업 전이 실험(Downstream Transfer Experiment)은 표현의 품질에 관한 상호 보완적인 관점을 제공한다. 선형 프로빙(Linear Probing)과 소수 샘플 평가(Few-shot Evaluation)는 학습된 특징(Learned Feature)이 쉽게 활용하고 재사용할 수 있는 정보를 포함하는지 추가적으로 밝혀낼 수 있다. 그러나 어떠한 개별 평가 방법도 보편적인 일반화(Universal Generalization)를 입증할 수는 없다.

궁극적으로 일반화(Generalization)와 표현 학습(Representation Learning)은 학습된 정보의 구조(Structure of Learned Information)가 지식을 원래의 맥락(Context)을 넘어 얼마나 효과적으로 적용할 수 있는지를 결정하기 때문에 서로 밀접하게 연결되어 있다. 효과적인 표현(Effective Representation)은 추상화(Abstraction), 정보 보존(Information Preservation), 불변성(Invariance), 판별 능력(Discriminative Capability), 적응성(Adaptability) 사이의 균형을 유지한다. 이러한 관계를 이해하는 것은 다양한 작업(Task), 데이터셋(Dataset), 운영 환경(Operating Environment)에서도 신뢰성을 유지할 수 있는 지능형 시스템(Intelligent System)을 개발하기 위한 근본적인 기반을 제공한다.

## 01.06 Visualization of Representations [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

표현 시각화(Visualization of Representations)는 연구자와 엔지니어가 지능형 시스템(Intelligent System)이 정보를 어떻게 조직화하고 인코딩하는지 조사할 수 있도록 하는 머신러닝(Machine Learning)의 필수적인 분석 기법(Analytical Technique)이다. 학습된 표현(Learned Representation)은 인간의 관찰을 통해 직접적으로 해석하기 어려운 고차원 공간(High-dimensional Space)에 존재하는 경우가 많다. 시각화(Visualization)는 이러한 표현의 내재적 구조(Underlying Structure), 의미적 관계(Semantic Relationship), 판별적 특성(Discriminative Characteristic)을 분석할 수 있는 접근 가능한 수단을 제공한다.

표현 공간(Representation Space)은 관측 데이터를 학습되거나 공학적으로 설계된 특징(Feature)에 대응하는 좌표(Coordinate)를 가진 수치 벡터(Numerical Vector)로 설명한다. 이러한 벡터는 의미 있는 통계적 관계(Statistical Relationship)를 포함할 수 있지만, 수백 또는 수천 개의 차원을 동시에 해석하는 것은 현실적으로 어렵다. 시각화 기법(Visualization Technique)은 원본 데이터의 선택된 속성(Property)을 최대한 보존하면서 표현을 2차원 공간(Two-dimensional Space) 또는 3차원 공간(Three-dimensional Space)으로 투영(Projection)함으로써 이러한 한계를 해결한다.

주성분 분석(Principal Component Analysis, PCA)은 고차원 표현(High-dimensional Representation)을 시각화하기 위해 널리 사용되는 선형 차원 축소 기법(Linear Dimensionality Reduction Technique)이다. 주성분 분석은 데이터셋에서 가장 큰 분산(Variance)을 포착하는 직교 방향(Orthogonal Direction)을 식별하고 관측 데이터를 선택된 주성분(Principal Component)으로 투영한다. 이러한 접근 방식은 계산 효율성(Computational Efficiency)과 수학적 해석 가능성(Mathematical Interpretability)을 제공하지만, 복잡한 비선형 구조(Nonlinear Structure)나 저분산 방향(Low-variance Direction)과 관련된 관계를 발견하지 못할 수도 있다.

t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding, t-SNE) 알고리즘은 표현 시각화를 위한 비선형 접근 방식(Nonlinear Approach)을 제공한다. 이 알고리즘은 관측 데이터 사이의 유사도(Similarity)를 설명하는 확률 분포(Probability Distribution)를 구성하고 저차원 공간(Low-dimensional Space)에서 이러한 관계를 보존하고자 한다. 이 기법은 국소 이웃 구조(Local Neighborhood)와 잠재적 군집(Potential Cluster)을 발견하는 데 특히 유용하지만, 분리된 군집 사이의 거리(Distance)가 원래의 관계를 정확하게 반영하지 않을 수도 있다.

균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)은 표현 공간을 조사하기 위한 또 다른 비선형 기법(Nonlinear Technique)을 제공한다. 이 기법은 내재적 다양체 구조(Underlying Manifold Structure)를 근사하는 이웃 그래프(Neighborhood Graph)를 구성하고 저차원 표현(Low-dimensional Representation)을 최적화한다. UMAP은 국소적 관계(Local Relationship)와 더욱 광범위한 조직화 패턴(Organizational Pattern)에 관한 유용한 통찰을 제공할 수 있지만, 그 결과는 하이퍼파라미터 설정(Parameter Setting), 거리 측정 지표(Distance Metric), 데이터에 관한 가정(Assumption)에 따라 달라진다.

학습된 표현의 시각화는 유사한 의미적 범주(Semantic Category)에 속하는 관측 데이터가 특징 공간(Feature Space) 내에서 서로 인접한 영역을 차지하는지 보여줄 수 있다. 예를 들어, 이미지 표현(Image Representation)은 객체 범주(Object Category), 환경 조건(Environmental Condition), 시각적 특성(Visual Characteristic)에 대응하는 식별 가능한 그룹(Group)을 형성할 수 있다. 그러나 명확하게 분리된 군집(Separated Cluster)이 반드시 표현이 의미 있는 의미론적 정보를 포착한다는 것을 입증하는 것은 아니다. 이러한 분리는 관련성이 낮은 상관관계(Irrelevant Correlation)로 인해 발생할 수도 있기 때문이다.

서로 다른 신경망 계층(Neural Network Layer)의 표현을 비교하는 것은 계층적 특징 학습(Hierarchical Feature Learning)에 관한 통찰을 제공한다. 초기 계층(Early Layer)은 국소적 질감(Local Texture), 색상(Color), 기하학적 패턴(Geometric Pattern)에 따라 관측 데이터를 조직화할 수 있으며, 심층 계층(Deeper Layer)은 객체 정체성(Object Identity)이나 작업 특화 특성(Task-specific Characteristic)을 강조할 수 있다. 이러한 중간 표현(Intermediate Representation)을 시각화하면 정보가 어떻게 점진적으로 변환되는지, 그리고 학습 과정에서 의미 있는 추상화(Meaningful Abstraction)가 형성되는지 식별하는 데 도움이 된다.

표현 시각화는 불변성(Invariance)과 등변성(Equivariance)에 대한 조사도 지원한다. 회전(Rotation), 평행이동(Translation), 조명 변화(Illumination Change)와 같은 통제된 변환(Controlled Transformation)이 적용된 관측 데이터는 공통 시각화 공간(Common Visualization Space)으로 투영될 수 있다. 불변적 표현(Invariant Representation)은 관련 변환에 대해 제한적인 변화를 나타내야 하는 반면, 등변적 표현(Equivariant Representation)은 예측 가능한 구조적 관계(Predictable Structural Relationship)를 보존해야 한다. 이러한 관계는 정량적 측정(Quantitative Measurement)과 함께 분석할 수 있다.

학습 과정에서 표현 공간의 변화(Evolution of Representation Space)는 학습 동작(Learning Behavior)에 관한 또 다른 중요한 관점을 제공한다. 서로 다른 학습 단계(Training Stage)에서 추출된 표현을 시각화하면 클래스 분리(Class Separation), 이웃 구조의 조직화(Neighborhood Organization), 특징 분포(Feature Distribution)의 변화를 확인할 수 있다. 이러한 관찰은 표현 붕괴(Representation Collapse), 불안정한 최적화(Unstable Optimization), 과도한 특화(Excessive Specialization)를 식별하는 데 도움이 될 수 있다. 다만 잘못된 시각적 해석(Misleading Visual Interpretation)을 방지하려면 일관된 투영 절차(Consistent Projection Procedure)를 사용하여 비교해야 한다.

실질적인 시각화 작업 흐름(Visualization Workflow)은 일반적으로 대표성 있는 관측 데이터(Representative Observation)를 사용하여 선택된 모델 계층(Model Layer)에서 특징 벡터(Feature Vector)를 추출하는 것으로 시작한다. 이러한 벡터는 목표 거리 측정 지표(Distance Metric)와 분석 목적(Analytical Objective)에 따라 차원 축소 이전에 정규화(Normalization) 또는 표준화(Standardization)가 필요할 수 있다. NumPy, PyTorch, scikit-learn, UMAP과 같은 파이썬 라이브러리(Python Library)는 특징 추출(Feature Extraction), 수치 처리(Numerical Processing), 투영(Projection), 시각화를 위한 실용적인 도구를 제공한다.

산점도(Scatter Plot)는 투영된 표현(Projected Representation)을 표시하기 위해 일반적으로 사용되며, 색상(Color)이나 마커(Marker)를 통해 클래스 레이블(Class Label), 운영 조건(Operating Condition), 기타 관련 속성(Relevant Attribute)을 나타낸다. 추가적인 분석 기법에는 유사도 행렬(Similarity Matrix), 거리 분포(Distance Distribution), 이웃 분석(Neighborhood Analysis), 특징 활성화 검사(Feature Activation Inspection)가 포함된다. 여러 시각화 방법을 결합하면 상호 보완적인 관점(Complementary Perspective)을 제공하고 개별 차원 축소 알고리즘(Dimensionality Reduction Algorithm)의 가정에 대한 의존성을 감소시킬 수 있다.

산업 인공지능(Industrial AI)과 로보틱스(Robotics)에서 표현 시각화는 카메라 이미지(Camera Image), 라이다 측정값(LiDAR Measurement), 센서 신호(Sensor Signal), 운영 상태(Operational State) 사이의 복잡한 관계를 조사하는 데 도움을 줄 수 있다. 엔지니어는 학습된 특징(Learned Feature)이 정상 운영 조건(Normal Operating Condition)과 비정상 이벤트(Abnormal Event)를 구별하는지, 또는 서로 다른 위치에서도 환경 관측 데이터(Environmental Observation)를 일관되게 조직화하는지 검토할 수 있다. 이러한 통찰은 센서 융합 개발(Sensor Fusion Development), 이상 탐지(Anomaly Detection), 배포 검증(Deployment Validation)을 지원할 수 있다.

시각화는 서로 다른 데이터셋이나 운영 환경(Operating Environment)에 걸쳐 일반화(Generalization)와 전이 학습(Transfer Learning)을 평가하는 데에도 유용하다. 원천 도메인(Source Domain)과 목표 도메인(Target Domain)에서 추출된 표현을 비교하여 잠재적인 분포 변화(Distribution Shift), 도메인 정렬(Domain Alignment), 의미적 일관성(Semantic Consistency)을 조사할 수 있다. 그러나 저차원 투영에서 나타나는 시각적 중첩(Visual Overlap)이 성공적인 지식 전이(Knowledge Transfer)를 보장하는 것은 아니며, 시각적 분석 결과는 후속 작업 성능 측정(Downstream Performance Measurement)을 통해 검증되어야 한다.

표현 시각화의 해석(Interpretation)은 알고리즘의 한계(Algorithmic Limitation)와 실험 조건(Experimental Condition)에 대한 신중한 고려를 요구한다. 투영 기법(Projection Method)은 필연적으로 일부 정보를 제거하며, 그 결과는 무작위 초기화(Random Initialization), 샘플 선택(Sample Selection), 정규화(Normalization), 하이퍼파라미터 구성(Hyperparameter Configuration)의 영향을 받을 수 있다. 이웃 구조 보존(Neighborhood Preservation), 신뢰도(Trustworthiness), 분류 정확도(Classification Accuracy), 검색 성능(Retrieval Performance)과 같은 정량적 측정 지표(Quantitative Metric)는 정성적 시각 분석(Qualitative Visual Analysis)을 보완해야 한다.

궁극적으로 표현 시각화(Visualization of Representations)는 고차원 계산 구조(High-dimensional Computational Structure)와 인간의 이해(Human Understanding)를 연결하는 가교 역할을 한다. 그 목적은 단순히 시각적으로 매력적인 투영 결과를 생성하는 것이 아니라 학습된 정보(Learned Information)가 어떻게 조직화(Organization), 변환(Transformation), 활용(Utilization)되는지 조사하는 것이다. 시각화를 정량적 평가(Quantitative Evaluation) 및 통제된 실험(Controlled Experiment)과 결합하는 것은 해석 가능하고(Interpretable), 강건하며(Robust), 일반화 가능한(Generalizable) 지능형 시스템(Intelligent System)을 개발하기 위한 체계적인 기반을 제공한다.

## 01.07 Representation in Deep Networks

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image10.png){width="7.268055555555556in" height="7.268055555555556in"}

심층 신경망에서의 표현(Representation in Deep Neural Networks)은 원시 관측 데이터(Raw Observation)를 의미 있는 정보로 변환하는 내부 계산 구조(Internal Computational Structure)를 의미한다. 수동으로 설계된 특징(Manually Engineered Feature)에 의존하는 경우가 많은 전통적인 머신러닝(Machine Learning) 접근 방식과 달리, 심층 신경망(Deep Neural Network)은 학습 가능한 변환(Trainable Transformation)이 연속적으로 적용되는 계층을 통해 표현을 학습한다. 이러한 표현은 지능형 시스템(Intelligent System)이 복잡한 관계를 발견하고 다양한 학습 목적(Learning Objective)에 적응할 수 있도록 한다.

심층 신경망의 각 계층(Layer)은 이전 계층(Preceding Layer)으로부터 전달받은 정보를 재구성하는 변환(Transformation)을 수행한다. 이러한 변환은 일반적으로 학습 가능한 매개변수(Trainable Parameter), 선형 연산(Linear Operation), 비선형 활성화 함수(Nonlinear Activation Function), 아키텍처 제약조건(Architectural Constraint)을 포함한다. 반복적인 변환을 통해 신경망은 목표 계산 작업(Computational Task)과 관련된 통계적 관계(Statistical Relationship)와 특성을 점진적으로 드러낼 수 있는 중간 표현(Intermediate Representation)을 구축한다.

계층적 표현 학습(Hierarchical Representation Learning)은 많은 심층 신경망을 정의하는 핵심적인 특성이다. 초기 계층(Early Layer)은 일반적으로 경계선(Edge), 질감(Texture), 국소적 변동(Local Variation), 단순한 통계적 의존성(Statistical Dependency)과 같은 기초적인 패턴(Elementary Pattern)을 포착한다. 중간 계층(Intermediate Layer)은 이러한 패턴을 더욱 복잡한 구조로 결합하며, 심층 계층(Deeper Layer)은 추상적 개념(Abstract Concept)과 의미적 관계(Semantic Relationship)를 인코딩할 수 있다. 이러한 계층 구조(Hierarchy)는 신경망이 상대적으로 단순한 계산 연산(Computational Operation)으로부터 정교한 표현을 구축할 수 있도록 한다.

비선형 활성화 함수(Nonlinear Activation Function)는 심층 신경망에서 높은 표현 능력을 가진 표현(Expressive Representation)을 개발하는 데 필수적인 역할을 수행한다. 비선형 변환(Nonlinear Transformation)이 없다면 연속적인 선형 계층(Linear Layer)은 단일 선형 변환(Linear Transformation)과 동등하게 유지되므로 학습 가능한 관계의 복잡성이 제한된다. ReLU, GELU, SiLU와 같은 활성화 함수(Activation Function)는 신경망이 복잡한 의존성(Complex Dependency)을 포착하고 관측 데이터를 더욱 유용한 특징 공간(Feature Space)으로 조직화하는 비선형 매핑(Nonlinear Mapping)을 구축할 수 있도록 한다.

합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 국소성(Spatial Locality), 매개변수 공유(Parameter Sharing), 계층적 특징 추출(Hierarchical Feature Extraction)을 활용하여 표현을 학습한다. 합성곱 필터(Convolutional Filter)는 서로 다른 공간적 위치(Spatial Location)에서 반복적으로 나타나는 패턴에 반응하여 중요한 구조적 관계(Structural Relationship)를 보존하는 특징 맵(Feature Map)을 생성한다. 연속적인 합성곱 계층(Convolutional Layer)은 유효 수용 영역(Effective Receptive Field)을 확장하여 표현이 점차 광범위한 공간적 문맥(Spatial Context)과 의미적 정보(Semantic Information)를 포함할 수 있도록 한다.

트랜스포머 아키텍처(Transformer Architecture)는 입력 요소(Input Element) 사이의 관계를 모델링하는 어텐션 메커니즘(Attention Mechanism)을 통해 표현을 구축한다. 셀프 어텐션(Self-attention)은 개별 토큰(Token)이 다른 토큰으로부터 문맥적 정보(Contextual Information)를 통합할 수 있도록 하며, 주변 관측 데이터에 의존하는 표현을 생성한다. 위치 정보(Positional Information), 순방향 변환(Feedforward Transformation), 다중 어텐션 헤드(Multiple Attention Heads)는 언어(Language), 비전(Vision), 멀티모달 응용(Multimodal Application) 전반에서 높은 표현 능력을 가진 표현을 개발하는 데 기여한다.

순환 신경망(Recurrent Neural Network, RNN)과 장단기 메모리 신경망(Long Short-Term Memory Network, LSTM)을 포함하는 순차적 신경망 아키텍처(Sequential Neural Architecture)는 이전 관측 데이터(Previous Observation)의 정보를 포함하는 표현을 구축한다. 이러한 내부 상태(Internal State)는 시간적 의존성(Temporal Dependency), 과거 문맥(Historical Context), 변화하는 패턴(Evolving Pattern)을 인코딩할 수 있다. 서로 다른 아키텍처는 시간적 모델링(Temporal Modeling)을 위한 고유한 메커니즘을 제공하지만, 공통적인 목적은 시퀀스(Sequence)를 해석하고 미래 상태(Future Condition)를 예측하는 데 필요한 정보를 보존하는 것이다.

심층 신경망에서 학습되는 표현은 학습 목적(Training Objective)의 영향을 크게 받는다. 분류 목적(Classification Objective)은 의미적 범주(Semantic Category)를 구별하는 특징을 학습하도록 유도하는 반면, 재구성 목적(Reconstruction Objective)은 관측 데이터를 복원하는 데 필요한 정보를 강조한다. 대조 학습 목적(Contrastive Objective)과 예측 목적(Predictive Objective)은 다른 형태의 구조적 조직화(Structural Organization)를 촉진한다. 결과적으로 동일한 아키텍처라도 서로 다른 학습 목적을 사용하여 최적화하면 상당히 다른 표현을 개발할 수 있다.

역전파(Backpropagation)는 예측 오차(Prediction Error)에 관한 정보를 신경망의 계산 계층(Computational Layer)을 통해 역방향으로 전달함으로써 표현 학습(Representation Learning)을 가능하게 한다. 경사 기반 최적화(Gradient-based Optimization)는 선택된 학습 목적을 개선하기 위해 학습 가능한 매개변수를 조정하며, 동시에 중간 표현을 변화시킨다. 이러한 종단간 학습 과정(End-to-End Learning Process)은 독립적으로 설계된 처리 단계(Processing Stage)를 요구하는 대신 특징 추출(Feature Extraction)과 작업 특화 예측(Task-specific Prediction)이 함께 발전할 수 있도록 한다.

정보 압축(Information Compression)과 추상화(Abstraction)는 신경망 아키텍처(Network Architecture), 학습 목적(Learning Objective), 데이터 특성(Data Characteristic) 사이의 상호작용(Interaction)을 통해 형성된다. 심층 표현(Deep Representation)은 예측(Prediction)이나 의사결정(Decision-making)과 관련된 정보를 유지하면서 중복된 변동(Redundant Variation)을 억제할 수 있다. 그러나 잔차 연결(Residual Connection), 확장된 특징 공간(Expanded Feature Space), 아키텍처 설계(Architectural Design)가 정보를 보존하거나 재분배할 수 있으므로 심층 계층이 반드시 더 적은 차원이나 더 적은 정보를 포함하는 것은 아니다.

내부 표현 공간(Internal Representation Space)의 기하학적 구조(Geometry)는 후속 학습 연산(Subsequent Learning Operation)의 효과에 영향을 미친다. 심층 신경망은 의미 있는 유사성(Meaningful Similarity)에 더욱 쉽게 접근할 수 있고 작업 관련 차이점(Task-relevant Distinction)을 더욱 쉽게 식별할 수 있도록 관측 데이터를 재구성할 수 있다. 이러한 변환은 결정 경계(Decision Boundary)를 단순화하거나 유사도 기반 검색(Similarity-based Retrieval)을 개선할 수 있지만, 결과적으로 형성되는 기하학적 구조는 아키텍처, 최적화 과정(Optimization Process), 학습 데이터의 통계적 속성(Statistical Property)에 따라 달라진다.

잔차 연결(Residual Connection), 정규화 기법(Normalization Technique), 어텐션 메커니즘(Attention Mechanism)은 심층 아키텍처(Deep Architecture) 전반에서 표현이 어떻게 발전하는지에 영향을 미친다. 잔차 연결은 정보 전파(Information Propagation)와 경사 흐름(Gradient Flow)을 원활하게 하며, 정규화는 최적화 안정성(Optimization Stability)을 향상시킬 수 있다. 어텐션 메커니즘은 서로 다른 요소로부터 정보를 선택적으로 결합한다. 이러한 아키텍처 구성 요소(Architectural Component)는 모든 계층이 이전 계층의 표현을 완전히 대체할 필요 없이 복잡한 표현을 구축할 수 있도록 지원한다.

산업 인공지능(Industrial AI)과 로보틱스(Robotics)에서 심층 표현은 카메라(Camera), 라이다(LiDAR), 레이더(Radar), 관성 센서(Inertial Sensor), 운영 기록(Operational Record)으로부터 획득한 이질적 관측 데이터(Heterogeneous Observation)를 통합할 수 있다. 서로 다른 신경망 구성 요소(Network Component)는 공간적 기하학(Spatial Geometry), 의미적 특성(Semantic Characteristic), 시간적 동역학(Temporal Dynamics), 환경적 문맥(Environmental Context)을 인코딩할 수 있다. 필수적인 물리적 정보(Physical Information)와 운영 정보(Operational Information)가 지속적으로 활용 가능한 상태로 유지된다면, 이러한 표현의 결합은 인식(Perception), 위치 추정(Localization), 모션 플래닝(Motion Planning), 자율 제어(Autonomous Control)를 지원할 수 있다.

심층 신경망의 표현을 평가(Evaluation)하려면 최종 예측 정확도(Final Prediction Accuracy)에만 의존하는 대신 중간 특징(Intermediate Feature)을 분석해야 한다. 시각화(Visualization), 선형 프로빙(Linear Probing), 특징 유사도 분석(Feature Similarity Analysis), 후속 작업 전이 실험(Downstream Transfer Experiment)은 표현 품질(Representation Quality)의 다양한 측면을 밝혀낼 수 있다. 이러한 평가는 중복 특징(Redundant Feature), 표현 붕괴(Representation Collapse), 과도한 특화(Excessive Specialization), 변화하는 데이터셋이나 배포 환경(Deployment Environment)에서의 일반화 한계(Generalization Limitation)를 식별하는 데 도움이 된다.

궁극적으로 심층 신경망에서의 표현 학습(Representation Learning in Deep Neural Networks)은 원시 관측 데이터와 고수준 계산 능력(Higher-level Computational Capability)을 연결함으로써 현대 인공지능(Modern Artificial Intelligence)의 근본적인 기반을 확립한다. 이러한 표현의 효과는 아키텍처 설계(Architectural Design), 학습 목적(Learning Objective), 정보 보존(Information Preservation), 일반화(Generalization)에 따라 달라진다. 내부 표현(Internal Representation)이 어떻게 형성되고 상호작용하는지를 이해하는 것은 효율적이고(Efficient), 해석 가능하며(Interpretable), 적응 가능한(Adaptable) 지능형 시스템(Intelligent System)을 개발하기 위해 필수적이다.
