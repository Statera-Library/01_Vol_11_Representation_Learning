**Volume 11. Representation Learning**

# 06. Transferable Representations

## 06.00 Transfer Learning Concept

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

전이 학습(Transfer Learning)은 하나의 학습 문제(Learning Problem)에서 획득한 지식을 다른 관련 문제의 성능 향상에 재사용하는 기계 학습 패러다임(Machine Learning Paradigm)이다. 모든 모델을 처음부터 학습시키는 대신, 전이 학습은 인공지능 시스템(Artificial Intelligence System)이 이전에 획득한 지식을 기반으로 발전할 수 있도록 한다. 이러한 접근 방식은 연산 요구량(Computational Requirements)을 줄이고, 데이터 효율성(Data Efficiency)을 향상시키며, 대상 데이터셋(Target Dataset)이 제한적인 경우 일반화 성능(Generalization Performance)을 향상시키는 데 도움이 된다.

전이 학습의 기본 원리(Fundamental Principle)는 서로 다른 학습 작업(Learning Tasks)이 공통적인 내재 구조(Underlying Structures), 패턴(Patterns), 의미적 관계(Semantic Relationships)를 공유하는 경우가 많다는 것이다. 학습 목표가 서로 다르더라도 입력 데이터를 이해하는 데 필요한 표현(Representations)은 상당 부분 중복될 수 있다. 따라서 충분히 다양한 데이터셋에서 의미 있는 표현을 학습한 모델은 이전에 접하지 못한 문제를 해결하기 위한 유용한 출발점이 될 수 있다.

전통적인 기계 학습(Traditional Machine Learning)은 일반적으로 학습 데이터(Training Data)와 테스트 데이터(Test Data)가 동일한 통계적 분포(Statistical Distribution)에서 비롯된다고 가정한다. 전이 학습은 서로 다른 도메인(Domains), 데이터셋(Datasets), 작업(Tasks) 사이에서 지식을 이동시킬 수 있도록 이러한 가정을 완화한다. 최초의 학습 환경을 원천 도메인(Source Domain)이라고 하며, 획득한 지식이 적용되는 환경을 대상 도메인(Target Domain)이라고 한다.

도메인(Domain)은 입력 특징 공간(Input Feature Space)과 이에 연관된 확률 분포(Probability Distribution)로 구성된다. 학습 작업(Learning Task)은 출력 공간(Output Space)과 예측 목표(Predictive Objective)로 구성된다. 전이 학습은 원천 도메인과 대상 도메인, 학습 작업 또는 이들 모두가 서로 다른 경우에 적용될 수 있다. 주요 목적은 원천 학습 과정(Source Learning Process)에서 획득한 유용한 정보를 활용하여 대상 학습(Target Learning)의 성능을 향상시키는 것이다.

표현 학습(Representation Learning)은 현대적인 전이 학습의 이론적 기반(Theoretical Foundation)과 연산적 기반(Computational Foundation)을 제공한다. 신경망(Neural Networks)은 연속적인 처리 계층(Processing Layers)을 통해 원시 관측 데이터(Raw Observations)를 점차 추상화된 내부 표현(Internal Representations)으로 변환한다. 이러한 표현은 최초의 학습 목표를 넘어 활용할 수 있는 기하학적 구조(Geometric Structures), 통계적 규칙성(Statistical Regularities), 문맥적 관계(Contextual Relationships), 의미적 정보(Semantic Information)를 인코딩할 수 있다.

컴퓨터 비전(Computer Vision)에서 신경망의 초기 계층(Early Layers)은 일반적으로 경계선(Edges), 질감(Textures), 색상(Colors), 공간적 패턴(Spatial Patterns)과 같은 기본적인 시각적 특징(Visual Features)을 학습한다. 중간 계층(Intermediate Layers)은 이러한 특징을 결합하여 더욱 복잡한 구조를 형성하며, 심층 계층(Deeper Layers)은 작업 특화 의미 정보(Task-Specific Semantic Information)를 포착하는 경우가 많다. 학습 과정에서 획득한 일반적인 시각 지식(Visual Knowledge)은 이후 객체 탐지(Object Detection), 이미지 분류(Image Classification), 영상 분할(Segmentation)에 활용될 수 있다.

자연어 처리(Natural Language Processing, NLP)에서도 유사한 원리가 적용된다. 언어 모델(Language Models)은 대규모 학습(Large-Scale Training)을 통해 단어(Words), 문장(Sentences), 문법적 구조(Grammatical Structures), 문맥적 의존성(Contextual Dependencies), 의미적 관계(Semantic Relationships)에 대한 표현을 학습한다. 이러한 표현은 각 응용 시스템이 언어를 독립적으로 학습하지 않고도 감성 분석(Sentiment Analysis), 문서 분류(Document Classification), 정보 추출(Information Extraction), 번역(Translation), 질의응답(Question Answering)을 수행할 수 있도록 지원한다.

전이 학습 과정(Transfer Learning Process)은 일반적으로 모델이 대규모 원천 데이터셋(Source Dataset)으로부터 일반적인 지식을 획득하는 사전 학습(Pretraining)에서 시작된다. 사전 학습된 모델(Pretrained Model)은 이후 하위 작업 학습(Downstream Learning)의 기반이 된다. 대상 작업의 요구사항에 따라 기존 매개변수(Parameters)를 유지하거나 부분적으로 수정하거나 광범위하게 갱신하여 새로운 목표에 더욱 적합한 표현을 개발할 수 있다.

특징 전이(Feature Transfer)는 학습된 지식을 재사용하는 가장 단순한 메커니즘(Mechanisms) 중 하나이다. 사전 학습된 신경망은 대상 관측 데이터(Target Observations)를 의미 있는 수치적 표현(Numerical Representations)으로 변환하는 특징 추출기(Feature Extractor)로 동작한다. 이후 별도의 예측 모델(Prediction Model)이 추출된 특징을 기반으로 학습한다. 이러한 접근 방식은 표현 획득(Representation Acquisition)과 작업 특화 학습(Task-Specific Learning)을 분리하여 학습 복잡도(Training Complexity)를 크게 줄일 수 있다.

미세 조정(Fine-Tuning)은 대상 학습 과정에서 사전 학습된 모델의 매개변수를 변경할 수 있도록 하는 더욱 적응적인 전이 메커니즘(Adaptive Transfer Mechanism)을 제공한다. 기존 표현에만 의존하는 대신, 미세 조정은 새로운 통계적 패턴(Statistical Patterns)과 작업 요구사항(Task Requirements)을 수용할 수 있도록 표현을 조정한다. 매개변수 수정 범위는 데이터셋의 크기(Dataset Size), 도메인 유사성(Domain Similarity), 연산 자원(Computational Resources), 과적합 위험(Risk of Overfitting)에 따라 결정된다.

동결된 표현(Frozen Representations)은 대상 데이터셋의 규모가 작거나 연산 자원이 제한적인 경우에 특히 유용하다. 사전 학습된 매개변수를 유지하면 학습 가능한 변수(Trainable Variables)의 수를 줄이고 이전에 획득한 지식을 보존하는 데 도움이 된다. 그러나 대상 환경(Target Environment)에 최초의 학습 과정에서 충분히 표현되지 않은 특성이 포함되어 있다면 동결된 표현만으로는 충분한 성능을 확보하기 어려울 수 있다.

도메인 적응(Domain Adaptation)은 원천 환경(Source Environment)과 대상 환경이 서로 다른 통계적 분포를 나타내는 상황을 다룬다. 예를 들어, 주간 영상(Daytime Images)을 사용하여 학습된 인지 모델(Perception Model)은 야간 환경(Nighttime Conditions)에 배포되었을 때 어려움을 겪을 수 있다. 도메인 적응은 작업 관련 정보(Task-Relevant Information)를 보존하면서 불필요한 환경적 변화(Environmental Variations)에 대한 민감도를 낮추는 표현을 개발하여 이러한 분포 차이(Distribution Discrepancies)를 줄이는 것을 목표로 한다.

전이 학습의 효과(Effectiveness)는 원천 지식(Source Knowledge)과 대상 요구사항(Target Requirements) 사이의 관계에 크게 의존한다. 긍정적 전이(Positive Transfer)는 이전에 획득한 지식이 대상 작업의 성능(Target Performance), 학습 속도(Learning Speed), 데이터 효율성을 향상시킬 때 발생한다. 부정적 전이(Negative Transfer)는 호환되지 않는 표현(Incompatible Representations)이나 잘못된 원천 가정(Source Assumptions)이 대상 학습을 방해하여 독립적인 학습(Independent Training)보다 낮은 성능을 나타낼 때 발생한다.

표현 재사용성(Representation Reusability)은 학습된 특징이 여러 학습 목표에서 얼마나 지속적으로 유용하게 활용될 수 있는지를 나타낸다. 재사용성이 높은 표현은 특정 데이터셋에 국한된 상관관계(Dataset-Specific Correlations)를 암기하는 대신 근본적인 특성(Fundamental Characteristics)을 포착한다. 이러한 표현의 품질은 하위 작업 성능(Downstream Performance), 선형 탐색(Linear Probing), 적응 효율성(Adaptation Efficiency), 강건성(Robustness), 처음부터 학습된 모델과의 비교를 통해 평가할 수 있다.

기반 모델(Foundation Models)은 전이 학습을 범용 아키텍처 패러다임(General-Purpose Architectural Paradigm)으로 확장한다. 다양한 데이터셋을 활용한 대규모 사전 학습(Large-Scale Pretraining)을 통해 이러한 모델은 수많은 하위 응용 작업(Downstream Applications)을 지원하는 광범위한 표현을 획득한다. 모델의 역량은 미세 조정, 경량 매개변수 갱신(Lightweight Parameter Updates), 문맥 기반 조건화(Contextual Conditioning)를 통해 새로운 작업에 적응할 수 있다. 그러나 이러한 범용성(Generality)이 모든 특수 환경(Specialized Environments)에서 신뢰할 수 있는 성능을 보장하는 것은 아니다.

산업 인공지능(Industrial AI)에서 전이 학습은 응용 분야에 특화된 데이터(Application-Specific Data)를 수집하고 라벨링(Labeling)하는 데 많은 비용이 발생할 수 있기 때문에 특히 중요하다. 제조 검사(Manufacturing Inspection), 의료 영상(Medical Imaging), 자율 로봇공학(Autonomous Robotics), 예지 보전(Predictive Maintenance)은 제한된 데이터 환경(Limited Data Conditions)에서 운영되는 경우가 많다. 적절한 사전 학습 표현(Pretrained Representations)을 재사용하면 개발을 가속화할 수 있지만, 실제 배포(Deployment) 이전에 엄격한 대상 도메인 검증(Target-Domain Validation)을 수행하는 것이 필수적이다.

전이 학습은 표현 학습과 자기 지도 학습(Self-Supervised Learning) 사이의 중요한 연결 관계를 형성한다. 자기 지도 학습 목표(Self-Supervised Objectives)는 모델이 라벨링되지 않은 관측 데이터(Unlabeled Observations)로부터 유용한 구조를 발견하도록 하며, 이후 지도 학습 기반 하위 작업(Supervised Downstream Tasks)을 지원할 수 있는 표현을 생성한다. 이러한 결합은 수동 데이터 주석(Manual Annotation)에 대한 의존도를 낮추고 적응 가능한 인공지능 시스템(Adaptable AI Systems)을 개발하기 위한 확장 가능한 기반(Scalable Foundation)을 제공한다.

궁극적으로 전이 학습은 기계 학습을 개별적으로 분리된 작업 특화 최적화(Task-Specific Optimization)에서 재사용 가능한 지식 획득 과정(Reusable Knowledge Acquisition Process)으로 전환한다. 핵심 목표는 단순히 모델의 매개변수를 재사용하는 것이 아니라, 의미 있는 표현을 보존하면서 새로운 요구사항에 적응시키는 것이다. 이러한 원리는 효율적인 학습(Efficient Learning), 광범위한 일반화(Broader Generalization), 더욱 유연한 인공지능 아키텍처(Flexible AI Architectures)의 발전을 지원한다.

## 06.01 Pretraining and Finetuning

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

사전 학습(Pretraining)과 미세 조정(Fine-Tuning)은 현대 인공지능 시스템(Artificial Intelligence Systems)에서 전이 가능한 표현(Transferable Representations)을 개발하기 위한 핵심 학습 전략(Learning Strategy)을 구성한다. 이러한 전략은 단일 응용 분야에 대해서만 모델을 최적화하는 대신, 지식 획득(Knowledge Acquisition)과 작업 특화 적응(Task-Specific Adaptation)을 분리한다. 모델은 먼저 원천 데이터셋(Source Dataset)으로부터 일반적인 표현을 학습하고, 이후 대상 작업(Target Task)의 요구사항에 맞게 이러한 표현을 조정한다.

사전 학습(Pretraining)은 모델이 상대적으로 규모가 크고 다양한 데이터 집합을 처리하면서 내부 표현(Internal Representations)을 개발하는 초기 학습 단계(Initial Learning Phase)이다. 주요 목적은 재사용 가능한 통계적 패턴(Statistical Patterns), 구조적 관계(Structural Relationships), 의미적 정보(Semantic Information)를 포착하는 것이다. 이렇게 생성된 모델은 무작위로 초기화된 매개변수(Randomly Initialized Parameters)보다 후속 학습을 더욱 효과적으로 지원할 수 있는 사전 지식 기반 매개변수 초기화(Informed Parameter Initialization)를 제공한다.

사전 학습의 효과(Effectiveness)는 학습 목표(Learning Objective)와 데이터의 내재 구조(Underlying Structure) 사이의 관계에 의존한다. 지도 사전 학습(Supervised Pretraining)은 라벨링된 예제(Labeled Examples)를 사용하여 판별적 표현(Discriminative Representations)을 개발하는 반면, 자기 지도 사전 학습(Self-Supervised Pretraining)은 관측 데이터로부터 직접 학습 신호(Learning Signals)를 생성한다. 비지도 학습 목표(Unsupervised Learning Objectives) 역시 수동으로 주석이 부여된 라벨(Manually Annotated Labels)에 의존하지 않고 모델이 의미 있는 구조를 발견하도록 유도할 수 있다.

컴퓨터 비전(Computer Vision)에서 사전 학습된 신경망(Pretrained Neural Networks)은 서로 다른 추상화 수준(Levels of Abstraction)에서 시각적 특성(Visual Characteristics)을 설명하는 계층적 표현(Hierarchical Representations)을 획득하는 경우가 많다. 초기 계층(Early Layers)은 경계선(Edges), 질감(Textures), 국소 패턴(Local Patterns)을 포착하며, 심층 계층(Deeper Layers)은 이러한 요소를 결합하여 점차 복잡한 의미적 구조(Semantic Structures)를 형성한다. 이러한 표현은 이후 이미지 분류(Image Classification), 객체 탐지(Object Detection), 영상 분할(Segmentation) 및 기타 시각 인식 작업(Visual Recognition Tasks)을 지원할 수 있다.

자연어 처리(Natural Language Processing, NLP)에서 사전 학습은 언어 모델(Language Models)이 언어적 정보(Linguistic Information)에 대한 문맥적 표현(Contextual Representations)을 획득할 수 있도록 한다. 마스킹된 토큰 예측(Masked Token Prediction)과 다음 토큰 예측(Next-Token Prediction)과 같은 학습 목표는 모델이 문법적 구조(Grammatical Structures), 의미적 관계(Semantic Relationships), 문맥적 의존성(Contextual Dependencies)을 학습하도록 유도한다. 획득된 표현은 번역(Translation), 문서 분류(Document Classification), 질의응답(Question Answering)을 포함한 하위 응용 작업(Downstream Applications)을 위한 재사용 가능한 기반을 제공한다.

미세 조정(Fine-Tuning)은 사전 학습된 모델(Pretrained Model)을 특정 대상 작업이나 운영 환경(Operational Environment)에 적응시키는 후속 학습 단계(Subsequent Learning Phase)이다. 이 과정에서 대상 도메인 데이터(Target-Domain Data)와 적절한 학습 목표를 사용하여 사전 학습된 매개변수의 일부 또는 전체를 갱신한다. 미세 조정은 가치 있는 원천 지식(Source Knowledge)을 보존하면서 대상 응용 분야의 요구사항과 충분히 정렬되지 않은 표현을 수정하는 것을 목표로 한다.

사전 학습에서 미세 조정으로의 전환(Transition)은 서로 다른 출력 공간(Output Space)을 수용하기 위해 모델 아키텍처(Model Architecture)를 수정하는 과정을 포함하는 경우가 많다. 사전 학습된 분류 헤드(Classification Head)는 대상 범주(Target Categories)에 맞게 설계된 새로운 예측 계층(Prediction Layer)으로 대체될 수 있다. 기반 특징 추출 네트워크(Feature Extraction Network)는 기존 표현을 제공하며, 새롭게 도입된 구성 요소(Components)는 하위 작업 목표(Downstream Objective)에 따라 이러한 표현을 해석하는 방법을 학습한다.

전체 미세 조정(Full Fine-Tuning)은 사전 학습된 모델의 모든 학습 가능한 매개변수(Trainable Parameters)를 갱신하여 네트워크 전체에서 내부 표현이 적응할 수 있도록 한다. 이러한 접근 방식은 원천 작업(Source Task)과 대상 작업이 상당히 다른 경우 높은 유연성(Flexibility)을 제공한다. 그러나 더 많은 연산 자원(Computational Resources)이 필요하며, 사용 가능한 대상 데이터셋의 규모가 상대적으로 작은 경우 과적합(Overfitting)이나 유용한 사전 학습 지식(Pretrained Knowledge)의 손상 위험을 증가시킬 수 있다.

부분 미세 조정(Partial Fine-Tuning)은 사전 학습된 특정 계층을 보존하면서 다른 계층을 갱신하는 대안적 전략(Alternative Strategy)을 제공한다. 초기 계층의 표현이 충분히 일반적인 특성(General Characteristics)을 포착하고 있다면 해당 계층을 동결(Frozen) 상태로 유지할 수 있으며, 심층 계층은 작업 특화 정보(Task-Specific Information)를 수용하도록 조정할 수 있다. 적절한 계층 동결 전략(Freezing Strategy)은 도메인 유사성(Domain Similarity), 모델 아키텍처, 데이터셋 크기(Dataset Size), 대상 학습 목표의 복잡도(Complexity)에 따라 결정된다.

학습률 선택(Learning Rate Selection)은 사전 학습된 매개변수가 이미 의미 있는 정보를 인코딩하고 있기 때문에 미세 조정 과정에서 특히 중요하다. 지나치게 큰 매개변수 갱신(Parameter Updates)은 유용한 표현을 손상시킬 수 있으며, 지나치게 작은 갱신은 충분한 적응(Adaptation)을 방해할 수 있다. 차등 학습률(Differential Learning Rates)은 새롭게 초기화된 구성 요소가 상대적으로 빠르게 학습하도록 하는 동시에, 사전 학습된 계층은 기존 지식을 보존할 수 있도록 더욱 점진적인 수정(Gradual Modifications)을 수행하게 한다.

매개변수 효율적 미세 조정(Parameter-Efficient Fine-Tuning, PEFT)은 학습 가능한 매개변수의 수를 제한하여 적응 비용(Adaptation Costs)을 줄인다. 어댑터(Adapters), 저랭크 적응(Low-Rank Adaptation, LoRA), 프롬프트 튜닝(Prompt Tuning)과 같은 기법은 대부분의 사전 학습된 가중치(Pretrained Weights)를 보존하면서 상대적으로 작은 매개변수 부분집합(Parameter Subsets)을 도입하거나 최적화한다. 이러한 접근 방식은 전체 매개변수 갱신에 상당한 메모리(Memory), 연산(Computation), 저장 공간(Storage)이 요구되는 대규모 기반 모델(Large Foundation Models)에서 특히 유용하다.

사전 학습 데이터(Pretraining Data)의 품질(Quality)과 다양성(Diversity)은 학습된 표현의 전이 가능성(Transferability)에 큰 영향을 미친다. 폭넓은 대표성을 가진 데이터셋(Representative Datasets)은 모델이 일반화 가능한 특성(Generalizable Characteristics)을 포착하도록 유도할 수 있지만, 범위가 좁거나 편향된 데이터셋(Biased Datasets)은 원천 데이터에 특화된 상관관계(Source-Specific Correlations)에 지나치게 의존하는 표현을 생성할 수 있다. 학습된 정보가 대상 도메인과 관련성이 낮다면 단순히 데이터셋의 규모를 확대하는 것만으로는 효과적인 전이(Effective Transfer)를 보장할 수 없다.

미세 조정은 새로운 작업에 대한 적응이 이전에 획득한 역량을 약화시키는 현상인 파국적 망각(Catastrophic Forgetting) 문제도 해결해야 한다. 정규화(Regularization), 선택적 매개변수 갱신(Selective Parameter Updates), 보수적인 학습률(Conservative Learning Rates), 대표적인 원천 데이터 예제(Representative Source Examples)의 포함은 이러한 문제를 완화하는 데 도움이 될 수 있다. 효과적인 적응을 위해서는 기존 지식의 보존(Knowledge Preservation)과 새로운 작업 특화 정보를 획득하기 위한 충분한 유연성 사이의 균형을 유지해야 한다.

사전 학습과 미세 조정을 평가(Evaluation)하기 위해서는 최종 예측 정확도(Final Predictive Accuracy)를 측정하는 것 이상의 과정이 필요하다. 무작위로 초기화된 모델(Randomly Initialized Models), 동결된 특징 추출기(Frozen Feature Extractors), 대안적 적응 전략(Alternative Adaptation Strategies)과의 비교는 전이된 지식(Transferred Knowledge)의 실질적인 기여도를 파악하는 데 도움이 된다. 데이터 효율성(Data Efficiency), 수렴 속도(Convergence Speed), 연산 비용(Computational Cost), 강건성(Robustness), 분포 변화(Distribution Shifts) 환경에서의 성능은 표현의 품질(Representation Quality)과 전이 가능성을 판단하기 위한 추가적인 근거를 제공한다.

궁극적으로 사전 학습과 미세 조정은 일반적인 지식 획득(General Knowledge Acquisition)과 특화된 적응(Specialized Adaptation)이 상호 보완적인 과정으로 작동하는 재사용 가능한 학습 아키텍처(Reusable Learning Architecture)를 확립한다. 이러한 접근 방식의 효과는 적절한 원천 데이터(Source Data), 학습 목표(Learning Objectives), 모델 아키텍처(Model Architectures), 적응 전략(Adaptation Strategies)의 선택에 의존한다. 이러한 메커니즘은 전이 가능한 표현(Transferable Representations), 기반 모델(Foundation Models), 확장 가능한 인공지능 개발(Scalable AI Development)을 위한 필수적인 기반을 제공한다.

## 06.02 Feature Transfer

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

특징 전이(Feature Transfer)는 원천 학습 작업(Source Learning Task)에서 획득한 표현을 재사용하여 서로 다른 대상 작업(Target Task)을 지원하는 전이 학습(Transfer Learning)의 핵심 메커니즘(Fundamental Mechanism)이다. 대상 데이터셋(Target Dataset)으로부터 모든 관련 특징을 직접 학습하는 대신, 모델은 이전에 개발된 내부 표현(Internal Representations)을 활용한다. 이러한 접근 방식은 일반적인 특징 획득(General Feature Acquisition)과 특화된 예측(Specialized Prediction) 및 의사결정(Decision-Making)을 분리함으로써 학습 효율성(Learning Efficiency)을 향상시킨다.

특징 전이의 기본 원리(Underlying Principle)는 서로 다른 학습 문제(Learning Problems)가 공통적인 구조적 특성(Structural Characteristics), 통계적 특성(Statistical Characteristics), 의미적 특성(Semantic Characteristics)을 공유하는 경우가 많다는 것이다. 예측 목표(Prediction Objectives)가 서로 다르더라도 입력을 해석하는 데 필요한 정보는 상당 부분 중복될 수 있다. 따라서 이러한 공통 특성을 포착하는 특징은 여러 데이터셋(Datasets), 응용 도메인(Application Domains), 하위 학습 목표(Downstream Learning Objectives)에서 지속적으로 유용하게 활용될 수 있다.

심층 신경망(Deep Neural Networks)에서 특징 전이는 학습된 표현의 계층적 구성(Hierarchical Organization)을 활용한다. 연속적인 네트워크 계층(Network Layers)은 원시 입력 데이터(Raw Input Data)를 서로 다른 수준의 정보를 설명하는 점차 추상화된 특징(Abstract Features)으로 변환한다. 하위 계층(Lower Layers)은 일반적으로 기본적인 패턴(Fundamental Patterns)을 포착하고, 중간 계층(Intermediate Layers)은 이러한 패턴의 조합을 표현하며, 심층 계층(Deeper Layers)은 더욱 특화된 의미적 관계(Semantic Relationships)를 인코딩하는 경우가 많다.

일반적인 특징 전이 과정(Feature Transfer Process)은 원천 데이터셋(Source Dataset)으로부터 이미 의미 있는 표현을 획득한 사전 학습 모델(Pretrained Model)에서 시작된다. 기존 예측 헤드(Prediction Head)를 제거하거나 우회하여 중간 또는 최종 은닉 계층 활성화(Hidden-Layer Activations)를 특징 벡터(Feature Vectors)로 사용할 수 있도록 한다. 이렇게 추출된 표현(Extracted Representations)은 대상 작업의 요구사항에 맞게 설계된 새로운 학습 구성 요소(Learning Component)의 입력으로 활용된다.

특징 추출(Feature Extraction)은 대상 학습(Target Learning) 과정에서 사전 학습된 네트워크의 매개변수(Parameters)를 변경하지 않는 일반적인 특징 전이 구현 방식(Implementation)이다. 사전 학습된 네트워크는 원시 관측 데이터(Raw Observations)를 학습된 특징 공간(Learned Feature Space)으로 매핑하는 고정 변환 함수(Fixed Transformation Function)로 동작한다. 하위 예측 구성 요소(Downstream Prediction Component)만 학습되므로 연산 요구량(Computational Requirements)이 감소하고 최적화해야 하는 매개변수의 수도 제한된다.

적절한 특징 추출 계층(Feature Extraction Layer)의 선택은 전이 성능(Transfer Performance)에 상당한 영향을 미친다. 초기 계층(Earlier Layers)은 다양한 환경에서 지속적으로 활용할 수 있는 일반적인 표현(General Representations)을 제공할 수 있는 반면, 심층 계층은 더욱 판별적이지만 작업 의존적인 정보(Task-Dependent Information)를 포함할 수 있다. 최적의 특징 추출 지점(Optimal Extraction Point)은 원천 작업과 대상 작업 사이의 유사성(Similarity), 모델 아키텍처(Model Architecture), 하위 예측에 필요한 정보에 따라 결정된다.

컴퓨터 비전(Computer Vision)에서 특징 전이는 대규모 이미지 데이터셋(Large Image Datasets)으로부터 학습된 시각적 표현(Visual Representations)을 특화된 인식 작업(Specialized Recognition Tasks)에 활용할 수 있도록 한다. 경계선(Edges), 질감(Textures), 형태(Shapes), 객체 구조(Object Structures)를 설명하는 특징은 제조 검사(Manufacturing Inspection), 의료 영상(Medical Imaging), 로봇 인지(Robotic Perception)에 재사용될 수 있다. 이러한 접근 방식은 특수 응용 분야에 필요한 충분한 라벨링 이미지(Labeled Images)를 수집하는 것이 어렵거나 많은 비용이 발생하는 경우에 특히 유용하다.

자연어 처리(Natural Language Processing, NLP)에서 사전 학습된 언어 모델(Pretrained Language Models)은 단어(Words), 문장(Sentences), 문서(Documents), 문맥적 관계(Contextual Relationships)에 대한 전이 가능한 표현(Transferable Representations)을 제공한다. 이러한 표현은 감성 분류(Sentiment Classification), 의미 기반 검색(Semantic Search), 문서 군집화(Document Clustering), 정보 추출(Information Extraction)을 지원할 수 있다. 모든 응용 분야에서 언어적 구조(Linguistic Structures)를 독립적으로 학습하는 대신, 하위 시스템(Downstream Systems)은 사전 학습된 언어 표현(Pretrained Language Representations)에 인코딩된 기존 지식을 활용한다.

특징 전이는 서로 다른 데이터 양식(Data Modalities) 사이의 관계를 설명하는 표현을 재사용함으로써 다중 모달 학습(Multimodal Learning)도 지원한다. 이미지와 텍스트의 쌍(Paired Images and Text)을 기반으로 사전 학습된 모델은 시각적 관측 데이터(Visual Observations)와 언어적 개념(Linguistic Concepts)을 연결하는 임베딩(Embeddings)을 제공할 수 있다. 이러한 표현은 교차 모달 검색(Cross-Modal Retrieval), 의미적 정렬(Semantic Alignment), 시각 인식(Visual Recognition), 언어 유도 인지(Language-Guided Perception)와 관련된 하위 응용 작업(Downstream Applications)을 가능하게 한다.

전이된 특징 공간(Transferred Feature Space)의 기하학적 구성(Geometric Organization)은 하위 학습(Downstream Learning)에서 중요한 역할을 수행한다. 효과적인 표현(Effective Representations)은 의미적으로 관련된 관측 데이터를 서로 가까운 위치에 배치하면서 서로 다른 범주(Categories) 사이의 의미 있는 구분을 보존한다. 이러한 관계가 대상 목표(Target Objective)와 정렬되어 있다면, 상대적으로 단순한 예측 모델(Prediction Models)도 기반 특징 추출기(Underlying Feature Extractor)를 광범위하게 수정하지 않고 높은 성능을 달성할 수 있다.

그러나 특징 전이가 자동으로 성능 향상(Performance Improvement)을 보장하는 것은 아니다. 원천 표현(Source Representations)은 관련성이 낮은 정보(Irrelevant Information), 데이터셋 특화 편향(Dataset-Specific Biases), 대상 도메인의 특성과 충돌하는 가정(Assumptions)을 포함할 수 있다. 이러한 특징이 하위 학습을 방해하면 부정적 전이(Negative Transfer)가 발생할 수 있다. 따라서 특화된 응용 분야에 사전 학습 표현을 도입하기 전에 원천-대상 호환성(Source-Target Compatibility)을 평가하는 것이 필수적이다.

특징 적응(Feature Adaptation)은 기존 표현이 유용한 정보를 포함하고 있지만 대상 요구사항(Target Requirements)과 충분히 정렬되지 않은 경우 전이 효과(Transfer Effectiveness)를 향상시킬 수 있다. 투영 계층(Projection Layers), 정규화 기법(Normalization Techniques), 특징 정렬 방법(Feature Alignment Methods), 선택적 매개변수 갱신(Selective Parameter Updates)은 전이된 표현을 완전히 대체하지 않고 수정할 수 있도록 한다. 이러한 메커니즘은 이전에 획득한 지식의 보존(Knowledge Preservation)과 새로운 통계적 패턴(Statistical Patterns)을 수용해야 하는 요구 사이의 균형을 유지한다.

전이된 특징의 품질(Quality)은 선형 탐색(Linear Probing), 최근접 이웃 분류(Nearest-Neighbor Classification), 군집화 분석(Clustering Analysis), 하위 예측 성능(Downstream Prediction Performance)을 통해 평가할 수 있다. 선형 탐색은 단순한 선형 예측 모델(Linear Prediction Model)을 통해 대상 정보를 얼마나 효과적으로 추출할 수 있는지를 측정한다. 무작위로 초기화된 표현(Randomly Initialized Representations) 및 독립적으로 학습된 모델(Independently Trained Models)과의 비교는 전이된 특징이 실질적인 학습 이점(Learning Advantages)을 제공하는지를 판단하는 데 도움이 된다.

공학적 관점(Engineering Perspective)에서 고정 특징 추출(Fixed Feature Extraction)은 여러 하위 응용 분야를 지원하는 재사용 가능한 표현 파이프라인(Reusable Representation Pipelines)을 구축할 수 있도록 한다. 기반 입력 데이터가 변경되지 않는 경우 특징 벡터를 사전에 계산(Precomputation)하고 저장(Storage)하여 경량 예측 모델(Lightweight Prediction Models)에 제공할 수 있다. 이러한 분리 구조(Separation)는 반복적인 연산 작업(Computational Work)을 줄이고, 실험 과정(Experimentation)을 단순화하며, 제한된 연산 자원(Constrained Computing Resources) 환경에서 효율적인 배포(Efficient Deployment)를 지원한다.

궁극적으로 특징 전이는 표현 학습(Representation Learning)과 재사용 가능한 인공지능 아키텍처(Reusable AI Architectures) 사이의 실질적인 연결 관계(Practical Connection)를 확립한다. 핵심 목표는 단순히 기존 신경망 구성 요소(Neural Network Components)를 재사용하는 것이 아니라, 학습된 특징 공간에 인코딩된 의미 있는 정보(Meaningful Information)를 활용하는 것이다. 효과적인 특징 전이는 표현 품질(Representation Quality), 원천-대상 호환성(Source-Target Compatibility), 적절한 특징 추출 전략(Feature Extraction Strategies), 체계적인 하위 작업 평가(Systematic Downstream Evaluation)에 의존한다.

## 06.03 Frozen vs Finetuned

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

동결된 표현(Frozen Representations)과 미세 조정된 표현(Fine-Tuned Representations)은 사전 학습된 모델(Pretrained Models)을 하위 학습 작업(Downstream Learning Tasks)에 적응시키기 위한 두 가지 핵심 전략(Fundamental Strategies)을 나타낸다. 동결된 표현은 특징 추출(Feature Extraction)을 담당하는 매개변수(Parameters)를 보존하는 반면, 미세 조정된 표현은 대상 학습(Target Training) 과정에서 이러한 매개변수가 변경될 수 있도록 한다. 두 전략 사이의 선택은 적응 능력(Adaptation Capability), 연산 효율성(Computational Efficiency), 일반화(Generalization), 표현 안정성(Representation Stability)에 영향을 미친다.

동결된 표현(Frozen Representation)은 사전 학습된 네트워크를 고정 특징 추출기(Fixed Feature Extractor)로 사용하여 획득된다. 하위 작업 학습(Downstream Training) 과정에서 기존 매개변수는 변경되지 않으며, 최적화(Optimization)는 새롭게 도입된 예측 구성 요소(Prediction Components)로 제한된다. 입력 관측 데이터(Input Observations)는 일관된 특징 공간(Consistent Feature Space)으로 변환되므로 대상 모델(Target Model)은 기반 표현 학습 메커니즘(Representation Learning Mechanism)을 수정하지 않고 이전에 획득한 지식을 활용할 수 있다.

미세 조정된 표현(Fine-Tuned Representations)은 대상 특화 학습 목표(Target-Specific Learning Objective)에 따라 사전 학습된 매개변수를 갱신함으로써 개발된다. 동결된 특징 추출(Frozen Feature Extraction)과 달리, 미세 조정(Fine-Tuning)은 하위 작업 학습 과정에서 내부 특징 공간(Internal Feature Space)이 변화할 수 있도록 한다. 이러한 유연성(Flexibility)은 모델이 새로운 통계적 관계(Statistical Relationships)를 포착하고, 관련 정보를 강조하며, 특화된 응용 분야의 요구사항을 더욱 효과적으로 수용할 수 있도록 기존 표현을 조정하게 한다.

동결(Freezing)과 미세 조정 사이의 차이는 신경망 표현(Neural Network Representations)의 계층적 구성(Hierarchical Organization)과 밀접한 관련이 있다. 초기 계층(Earlier Layers)은 서로 다른 작업에서도 유용하게 활용될 수 있는 일반적인 특성(General Characteristics)을 인코딩하는 경우가 많지만, 심층 계층(Deeper Layers)은 더욱 특화된 정보(Specialized Information)를 포함할 수 있다. 따라서 일반적인 계층을 보존하면서 작업 의존적 계층(Task-Dependent Layers)을 적응시키는 것은 지식 보존(Knowledge Retention)과 유연성 사이의 효과적인 균형을 제공할 수 있다.

동결된 표현은 사용 가능한 대상 데이터셋(Target Dataset)의 규모가 작은 경우에 특히 유리하다. 최적화를 제한된 수의 매개변수로 한정하면 학습 가능한 모델의 유효 용량(Effective Capacity)이 감소하고 과적합 위험(Risk of Overfitting)을 줄일 수 있다. 이러한 전략은 사전 학습된 특징(Pretrained Features)이 이미 대상 목표(Target Objective)에 필요한 정보를 포착하고 있으며, 광범위한 매개변수 적응(Parameter Adaptation)이 불필요한 복잡도(Complexity)를 초래할 수 있는 경우에 특히 유용하다.

미세 조정은 원천 도메인(Source Domain)과 대상 도메인(Target Domain) 사이에 상당한 차이가 존재할 때 더욱 중요해진다. 사전 학습된 모델은 유용한 일반 지식(General Knowledge)을 획득했더라도 특화된 환경(Specialized Environment)에서 중요한 특성에 충분히 민감하지 않을 수 있다. 선택된 네트워크 매개변수 또는 전체 매개변수를 갱신하면 표현이 이러한 특성에 더욱 민감하게 반응할 수 있으며, 하위 예측 성능(Downstream Predictive Performance)을 향상시킬 가능성이 있다.

연산 효율성(Computational Efficiency)은 두 접근 방식 사이의 주요 실질적 차이점이다. 동결된 특징 추출기(Frozen Feature Extractors)는 일반적으로 해당 매개변수에 대한 기울기 계산(Gradient Computation)을 제거하여 학습 메모리 요구량(Training Memory Requirements)과 최적화 비용(Optimization Costs)을 감소시킨다. 입력 데이터(Input Data)와 전처리(Preprocessing)가 고정되어 있는 경우, 추출된 특징을 캐싱(Caching)하고 재사용할 수도 있으므로 여러 하위 예측 모델(Downstream Prediction Models)을 활용한 신속한 실험(Rapid Experimentation)이 가능하다.

전체 미세 조정(Full Fine-Tuning)은 학습 가능한 네트워크 전체에서 기울기 계산과 매개변수 갱신(Parameter Updates)을 요구한다. 이러한 과정은 연산 요구량(Computational Demands)을 증가시키며, 중간 활성화 값(Intermediate Activations), 기울기(Gradients), 최적화기 상태(Optimizer States)를 저장하기 위한 추가적인 메모리가 필요할 수 있다. 전체 미세 조정은 상당한 적응 용량(Adaptation Capacity)을 제공하지만, 대규모 기반 모델(Large Foundation Models)이나 제한된 하드웨어 인프라(Hardware Infrastructure)를 사용하는 경우 자원 요구량(Resource Requirements)이 지나치게 커질 수 있다.

표현 안정성(Representation Stability)은 또 다른 중요한 고려사항(Consideration)이다. 동결된 모델(Frozen Models)은 전처리와 추론 동작(Inference Behavior)이 변경되지 않는 한 입력 관측 데이터와 특징 벡터(Feature Vectors) 사이의 일관된 매핑(Consistent Mapping)을 유지한다. 이러한 일관성(Consistency)은 서로 다른 구성 요소가 시간이 지나도 호환성을 유지해야 하는 공유 표현 공간(Shared Representation Space)에 의존하는 벡터 데이터베이스(Vector Databases), 의미 기반 검색(Semantic Retrieval), 다중 모델 시스템(Multi-Model Systems)에서 중요하다.

미세 조정은 기존 표현 공간(Representation Space)의 기하학적 구조(Geometric Structure)를 변경할 수 있다. 모델이 새로운 목표에 적응함에 따라 임베딩 사이의 거리(Distances Between Embeddings), 의미적 군집(Semantic Clusters), 관측 데이터 사이의 관계가 변화할 수 있다. 이러한 변화는 대상 성능(Target Performance)을 향상시킬 수 있지만, 이전에 생성된 임베딩(Previously Generated Embeddings)과의 호환성(Compatibility)을 감소시키거나 최초의 사전 학습 과정(Pretraining Process)에서 획득한 역량(Capabilities)을 약화시킬 수도 있다.

파국적 망각(Catastrophic Forgetting)은 광범위한 미세 조정(Extensive Fine-Tuning)에서 발생할 수 있는 잠재적 한계(Potential Limitation)이다. 제한된 범위의 대상 도메인 데이터(Target-Domain Data)를 사용하여 사전 학습된 매개변수를 과도하게 수정하면 모델은 이전에 획득한 일반 지식을 상실할 수 있다. 보수적인 학습률(Conservative Learning Rates), 정규화(Regularization), 선택적 매개변수 갱신(Selective Parameter Updates), 대표성 있는 학습 데이터(Representative Training Data)는 모델이 특화된 표현(Specialized Representations)을 획득하는 동시에 유용한 기존 역량을 보존하는 데 도움이 될 수 있다.

부분 미세 조정(Partial Fine-Tuning)은 완전히 동결된 표현(Completely Frozen Representations)과 전체 학습 가능한 표현(Fully Trainable Representations) 사이의 중간 전략(Intermediate Strategy)을 제공한다. 선택된 네트워크 계층은 변경되지 않은 상태로 유지되며, 다른 계층은 하위 작업 목표(Downstream Objective)에 따라 최적화된다. 점진적 동결 해제(Gradual Unfreezing)는 추가적인 계층이 순차적으로 적응할 수 있도록 이러한 접근 방식을 확장하며, 표현 수정(Representation Modification)의 범위를 제어하면서 대상 요구사항에 대응할 수 있도록 한다.

매개변수 효율적 미세 조정(Parameter-Efficient Fine-Tuning, PEFT)은 사전 학습된 모든 매개변수를 갱신하지 않고 추가적인 적응 메커니즘(Adaptation Mechanisms)을 도입한다. 어댑터(Adapters)와 저랭크 적응(Low-Rank Adaptation, LoRA) 방법은 대부분 또는 전체의 기존 가중치(Original Weights)를 보존하면서 네트워크 동작(Network Behavior)을 수정하는 학습 가능한 구성 요소(Trainable Components)를 도입한다. 이러한 기법은 기존 백본(Backbone)이 동결된 상태에서도 작업 적응형 표현(Task-Adapted Representations)을 생성할 수 있으며, 연산 효율성과 향상된 적응 능력을 결합한다.

컴퓨터 비전(Computer Vision)과 자연어 처리(Natural Language Processing, NLP)에서 적절한 전략은 사전 학습된 표현과 하위 작업 요구사항(Downstream Requirements) 사이의 유사성(Similarity)에 따라 결정된다. 동결된 시각 인코더(Frozen Visual Encoder)는 관련 이미지 분류 문제(Image Classification Problem)에 충분한 특징을 제공할 수 있지만, 특화된 산업 검사(Specialized Industrial Inspection)는 미세 조정을 통해 성능을 향상시킬 수 있다. 마찬가지로 동결된 언어 임베딩(Frozen Language Embeddings)은 의미 기반 검색을 지원할 수 있지만, 특화된 언어 이해(Specialized Language Understanding)에는 추가적인 적응이 필요할 수 있다.

동결된 표현과 미세 조정된 표현을 평가(Evaluation)하기 위해서는 일관된 실험 조건(Experimental Conditions)에서 통제된 비교(Controlled Comparisons)를 수행해야 한다. 예측 정확도(Predictive Accuracy), 데이터 효율성(Data Efficiency), 수렴 속도(Convergence Speed), 학습 비용(Training Cost), 강건성(Robustness), 표현 안정성을 모두 고려해야 한다. 선형 탐색(Linear Probing)은 기존 표현 품질(Representation Quality)을 측정하기 위한 유용한 기준선(Baseline)을 제공하며, 미세 조정 실험(Fine-Tuning Experiments)은 적응을 통해 어느 정도의 추가적인 성능을 획득할 수 있는지를 보여준다.

궁극적으로 동결된 표현과 미세 조정된 표현은 어느 한쪽이 보편적으로 우수하거나 열등한 대안이 아니라 상호 보완적인 접근 방식(Complementary Approaches)을 나타낸다. 동결된 표현은 지식 보존(Knowledge Preservation), 일관성(Consistency), 연산 효율성을 우선시하는 반면, 미세 조정된 표현은 유연성과 대상 특화 최적화(Target-Specific Optimization)를 강조한다. 효과적인 전이 학습(Effective Transfer Learning)을 위해서는 표현 품질, 운영 요구사항(Operational Requirements), 사용 가능한 자원(Available Resources) 사이의 균형을 유지할 수 있는 적응 전략(Adaptation Strategy)을 선택해야 한다.

## 06.04 Domain Adaptation

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

도메인 적응(Domain Adaptation)은 원천 도메인(Source Domain)과 대상 도메인(Target Domain) 사이의 통계적 분포(Statistical Distributions) 차이를 다루는 전이 학습(Transfer Learning)의 특화된 분야이다. 주요 목적은 하나의 환경에서 학습된 모델이 다른 관련 환경에서도 효과적으로 동작할 수 있도록 하는 것이다. 동일한 데이터 분포(Data Distributions)를 가정하는 대신, 도메인 적응은 환경적 변화(Environmental Variations)를 명시적으로 고려하고 도메인 경계(Domain Boundaries)를 넘어 지속적으로 활용할 수 있는 표현(Representations)을 개발한다.

도메인(Domain)은 입력 특징 공간(Input Feature Space)과 해당 공간에 연관된 확률 분포(Probability Distribution)로 정의된다. 원천 도메인은 모델이 최초로 지식을 획득하는 데 필요한 데이터를 제공하며, 대상 도메인은 획득한 지식이 적용되어야 하는 환경을 나타낸다. 도메인 적응은 일반적으로 입력 데이터의 특성(Input Data Characteristics)이 서로 다르더라도 기반 예측 작업(Underlying Prediction Task)은 동일하게 유지되거나 밀접한 관련성을 가진다고 가정한다.

도메인 변화(Domain Shift)는 대상 데이터(Target Data)의 통계적 특성(Statistical Properties)이 원천 학습(Source Training) 과정에서 접했던 특성과 다를 때 발생한다. 이러한 차이는 환경 조건(Environmental Conditions), 센서 특성(Sensor Characteristics), 지리적 위치(Geographical Locations), 데이터 획득 절차(Acquisition Procedures), 모집단 특성(Population Characteristics)의 변화에서 비롯될 수 있다. 기존 도메인에서 높은 정확도를 나타내는 모델도 이러한 익숙하지 않은 분포(Unfamiliar Distributions)에 노출되면 상당한 성능 저하(Performance Degradation)를 경험할 수 있다.

서로 다른 형태의 분포 변화(Distribution Shift)는 서로 다른 적응 전략(Adaptation Strategies)을 요구한다. 공변량 변화(Covariate Shift)는 입력과 라벨 사이의 조건부 관계(Conditional Relationship)가 안정적으로 유지되는 동안 입력 분포(Input Distribution)가 변화하는 현상을 의미한다. 라벨 변화(Label Shift)는 클래스 조건부 입력 분포(Class-Conditional Input Distributions)가 안정적으로 유지되는 동안 클래스 확률(Class Probabilities)이 변화하는 현상이다. 개념 변화(Concept Shift)는 관측 데이터와 이에 대응하는 대상 출력(Target Outputs) 사이의 관계가 변화할 때 발생한다.

표현 학습(Representation Learning)은 도메인 차이(Domain Differences)를 해결하기 위한 핵심 메커니즘(Central Mechanism)을 제공한다. 도메인 적응은 원시 입력 특성(Raw Input Characteristics)에만 의존하는 대신, 서로 다른 환경에서 공유되는 정보를 포착하는 특징 공간(Feature Spaces)을 구축하고자 한다. 효과적인 표현(Effective Representations)은 작업 관련 의미적 구조(Task-Relevant Semantic Structures)를 보존하면서 예측 목표(Prediction Objective)에 의미 있게 기여하지 않는 도메인 특화 변화(Domain-Specific Variations)에 대한 민감도를 감소시킨다.

지도 도메인 적응(Supervised Domain Adaptation)은 원천 도메인과 대상 도메인 모두에서 라벨링된 예제(Labeled Examples)를 사용하여 적응 과정(Adaptation Process)을 유도한다. 대상 라벨(Target Labels)은 사전 학습된 표현(Pretrained Representations)이 새로운 환경을 수용하기 위해 어떻게 변화해야 하는지에 대한 직접적인 정보를 제공한다. 이러한 접근 방식은 상대적으로 제한된 대상 데이터 주석(Target Annotations)만으로도 효과적인 적응을 달성할 수 있으며, 특히 원천 모델(Source Model)이 이미 관련 구조적 특성(Structural Characteristics)과 의미적 특성(Semantic Characteristics)을 포착하고 있는 경우에 유용하다.

비지도 도메인 적응(Unsupervised Domain Adaptation)은 라벨링된 원천 데이터(Labeled Source Data)와 라벨링되지 않은 대상 데이터(Unlabeled Target Data)를 사용할 수 있는 상황을 다룬다. 직접적인 대상 지도 신호(Target Supervision)가 없기 때문에 모델은 통계적 정렬(Statistical Alignment), 일관성 학습(Consistency Learning), 기타 간접 학습 신호(Indirect Learning Signals)를 통해 전이 가능한 구조(Transferable Structures)를 식별해야 한다. 핵심 과제는 대상 범주(Target Categories)를 정확하게 구분하는 데 필요한 판별적 정보(Discriminative Information)를 손상시키지 않으면서 도메인 간 차이(Domain Discrepancies)를 줄이는 것이다.

준지도 도메인 적응(Semi-Supervised Domain Adaptation)은 소량의 라벨링된 대상 예제(Labeled Target Examples)와 대규모의 라벨링되지 않은 대상 관측 데이터(Unlabeled Target Observations)를 결합한다. 라벨링된 예제는 작업 특화 지침(Task-Specific Guidance)을 제공하는 반면, 라벨링되지 않은 데이터는 대상 환경의 광범위한 통계적 구조(Statistical Structure)를 드러낸다. 이러한 결합은 포괄적인 데이터 주석(Comprehensive Annotation)이 현실적으로 어렵거나 비용이 많이 발생하거나 전문 지식(Specialized Expertise)에 의존하는 경우 적응 효율성(Adaptation Efficiency)을 향상시킬 수 있다.

특징 분포 정렬(Feature Distribution Alignment)은 원천 표현(Source Representations)과 대상 표현(Target Representations) 사이의 통계적 차이(Statistical Differences)를 줄이기 위해 널리 사용되는 도메인 적응 전략이다. 최대 평균 불일치(Maximum Mean Discrepancy, MMD)는 재생 커널 힐베르트 공간(Reproducing Kernel Hilbert Space, RKHS)에서의 표현을 통해 분포를 비교하며, 상관관계 정렬(Correlation Alignment, CORAL)은 특징 공분산 행렬(Feature Covariance Matrices) 사이의 차이를 감소시킨다. 이러한 방법은 더욱 일관된 교차 도메인 특징 공간(Cross-Domain Feature Spaces)의 개발을 유도한다.

적대적 도메인 적응(Adversarial Domain Adaptation)은 추출된 특징이 원천 환경(Source Environment)에서 비롯되었는지 또는 대상 환경(Target Environment)에서 비롯되었는지를 식별하는 도메인 판별기(Domain Discriminator)를 도입한다. 특징 추출기(Feature Extractor)는 주요 예측 작업(Primary Prediction Task)을 지원하는 동시에 도메인 식별(Domain Identification)을 어렵게 만드는 표현을 생성하도록 학습된다. 이러한 경쟁적 학습 메커니즘(Competitive Learning Mechanism)은 도메인 불변 특징(Domain-Invariant Features)의 획득을 유도하지만, 무분별한 정렬(Indiscriminate Alignment)은 유용한 작업 관련 정보(Task-Related Information)까지 제거할 수 있다.

클래스 조건부 정렬(Class-Conditional Alignment)은 개별 관측 데이터와 연관된 의미적 범주(Semantic Categories)를 고려함으로써 분포 일치(Distribution Matching)를 확장한다. 범주 간 관계(Category Relationships)를 보존하지 않고 전체 특징 분포(Feature Distributions)를 정렬하면 서로 다른 클래스에 속하는 샘플을 잘못 연결할 수 있다. 클래스 인식 적응(Class-Aware Adaptation)은 의미 있는 클래스 경계(Class Boundaries)를 유지하면서 도메인 간 차이를 감소시키고, 이를 통해 전이된 표현(Transferred Representations)의 신뢰성(Reliability)을 향상시키는 것을 목표로 한다.

의사 라벨링(Pseudo-Labeling)과 자기 학습(Self-Training)은 라벨링되지 않은 대상 데이터에 모델을 적응시키기 위한 추가적인 메커니즘을 제공한다. 원천 데이터로 학습된 모델(Source-Trained Model)은 대상 관측 데이터에 대한 예측(Predictions)을 생성하며, 충분히 신뢰할 수 있는 예측은 이후 임시 학습 라벨(Provisional Training Labels)로 활용된다. 반복적 적응(Iterative Adaptation)은 대상 표현을 향상시킬 수 있지만, 신뢰도(Confidence)와 불확실성(Uncertainty)을 신중하게 관리하지 않으면 부정확한 의사 라벨(Pseudo-Labels)이 확증 편향(Confirmation Bias)을 통해 기존 오류를 강화할 수 있다.

컴퓨터 비전(Computer Vision)에서 도메인 적응은 운영 환경(Operational Environments)에 따라 시각적 외관(Visual Appearance)이 변화하는 경우에 특히 중요하다. 합성 이미지(Synthetic Images), 통제된 실험실 조건(Controlled Laboratory Conditions), 주간 관측 데이터(Daytime Observations)를 사용하여 학습된 모델은 실제 배포(Deployment) 과정에서 서로 다른 조명(Lighting), 질감(Textures), 기상 조건(Weather Conditions), 센서 잡음(Sensor Noise)에 직면할 수 있다. 적응 기법(Adaptation Techniques)은 이러한 환경적 차이에도 불구하고 객체의 정체성(Object Identity)과 기하학적 정보(Geometric Information)를 보존하는 것을 목표로 한다.

자연어 처리(Natural Language Processing, NLP)에서 도메인 적응은 사전 학습된 언어 표현(Pretrained Language Representations)이 특화된 전문 용어(Specialized Terminology), 문체(Writing Styles), 문맥적 관계(Contextual Relationships)를 수용할 수 있도록 한다. 일반 텍스트(General Text)를 기반으로 학습된 모델은 의료 기록(Medical Records), 법률 문서(Legal Documents), 산업 유지보수 보고서(Industrial Maintenance Reports)를 처리하기 전에 추가적인 적응이 필요할 수 있다. 도메인 특화 지속 사전 학습(Domain-Specific Continued Pretraining)과 작업 적응(Task Adaptation)은 유용한 언어적 지식(Linguistic Knowledge)을 보존하면서 표현의 관련성(Representation Relevance)을 향상시킬 수 있다.

도메인 적응은 로봇공학(Robotics)과 물리적 인공지능(Physical AI)에서도 중요한 역할을 수행하며, 특히 시뮬레이션에서 실제 환경으로 지식을 전이하는 과정(Simulation-to-Real Transfer)에서 중요하다. 센서 측정값(Sensor Measurements), 표면 특성(Surface Properties), 동역학(Dynamics), 환경 조건의 차이는 시뮬레이션 기반 학습 모델(Simulation-Trained Models)의 신뢰성을 감소시킬 수 있다. 표현 적응(Representation Adaptation)은 이러한 차이를 극복하는 데 도움이 되지만, 신뢰할 수 있는 운영(Dependable Operation)을 위해서는 실제 물리 환경에서의 검증(Physical Validation)이 여전히 필수적이다.

도메인 적응의 평가(Evaluation)는 단순히 통계적 차이의 감소에 의존하는 것이 아니라 대상 도메인 성능(Target-Domain Performance)을 체계적으로 측정해야 한다. 예측 정확도(Predictive Accuracy), 클래스별 성능(Class-Specific Performance), 강건성(Robustness), 보정(Calibration), 부정적 전이(Negative Transfer)를 적절한 원천 데이터 전용 기준 모델(Source-Only Baselines) 및 대상 데이터 학습 기준 모델(Target-Trained Baselines)과 비교하여 검토해야 한다. 궁극적으로 성공적인 도메인 적응은 작업 관련 정보를 손상시키지 않으면서 의미 있는 도메인 차이를 수용하고 전이 가능한 지식(Transferable Knowledge)을 보존하는 것이다.

## 06.05 Representation Reusability

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

표현 재사용성(Representation Reusability)은 학습된 표현(Learned Representations)이 전체 재학습(Complete Retraining) 없이 여러 하위 작업(Downstream Tasks), 데이터셋(Datasets), 응용 환경(Application Environments)을 지원할 수 있는 능력을 의미한다. 모든 학습 문제에 대해 독립적인 특징 추출 메커니즘(Feature Extraction Mechanisms)을 개발하는 대신, 재사용 가능한 표현(Reusable Representations)은 인코딩된 지식(Encoded Knowledge)의 공유 기반(Shared Foundation)을 제공한다. 이러한 능력은 효율적인 전이 학습(Transfer Learning)과 확장 가능한 인공지능 시스템(Scalable AI Systems)의 핵심 요소이다.

표현 재사용성의 근본적인 동기(Fundamental Motivation)는 많은 학습 작업이 공통적인 기반 정보(Common Underlying Information)에 의존한다는 관찰에서 비롯된다. 객체 인식(Object Recognition), 의미적 분류(Semantic Classification), 유사도 추정(Similarity Estimation), 문맥적 이해(Contextual Understanding)는 서로 중복되는 구조적 또는 의미적 지식(Structural or Semantic Knowledge)을 요구할 수 있다. 따라서 이러한 공통 특성(Shared Properties)을 포착하는 표현은 최초 학습 과정(Original Training Process)에서 경험했던 목표를 넘어 다양한 목표를 지원할 수 있다.

재사용 가능한 표현은 특화 수준(Degree of Specialization)에서 고도로 작업 특화된 표현(Task-Specific Representations)과 차이가 있다. 작업 특화 표현은 특정 목표에 대해 뛰어난 성능을 달성할 수 있지만, 관련성이 낮은 응용 분야에서는 제한적인 가치를 제공할 수 있다. 반면, 광범위하게 재사용 가능한 표현(Broadly Reusable Representations)은 다양하고 의미 있는 정보(Meaningful Information)를 보존하며, 서로 다른 하위 학습 작업(Downstream Learning Tasks)의 요구사항에 따라 이러한 정보를 선택적으로 접근하고 적응시킬 수 있도록 한다.

심층 신경망(Deep Neural Networks)의 계층적 구조(Hierarchical Structure)는 표현 재사용성에 상당한 기여를 한다. 초기 네트워크 계층(Earlier Network Layers)은 일반적인 통계적 패턴(General Statistical Patterns)을 포착하는 경우가 많으며, 중간 계층(Intermediate Layers)과 심층 계층(Deeper Layers)은 점차 복잡한 관계(Complex Relationships)를 인코딩한다. 그러나 하위 작업은 기본적인 입력 특성(Fundamental Input Characteristics)뿐만 아니라 추상적인 의미 정보(Abstract Semantic Information)를 요구할 수 있으므로, 재사용성이 가장 높은 계층이 반드시 가장 초기의 계층인 것은 아니다.

대규모의 다양한 데이터셋(Large and Diverse Datasets)을 활용한 사전 학습(Pretraining)은 모델을 광범위한 관측 데이터(Observations)와 관계(Relationships)에 노출함으로써 표현 재사용성을 향상시킬 수 있다. 데이터 다양성(Data Diversity)은 제한적인 데이터셋 특화 패턴(Dataset-Specific Patterns)보다 일반화 가능한 구조(Generalizable Structures)의 학습을 유도한다. 그러나 데이터셋의 규모만으로 재사용성이 보장되는 것은 아니며, 학습 목표(Training Objectives), 데이터 품질(Data Quality), 데이터 포괄 범위(Coverage), 아키텍처 특성(Architectural Characteristics)도 학습된 표현 내부에 보존되는 정보에 영향을 미친다.

자기지도 학습(Self-Supervised Learning)은 라벨링되지 않은 데이터(Unlabeled Data)의 구조로부터 직접 학습 신호(Learning Signals)를 도출함으로써 재사용 가능한 표현을 위한 효과적인 기반을 제공한다. 대조 학습(Contrastive Learning), 마스킹 예측(Masked Prediction), 재구성 기반 학습 목표(Reconstruction-Based Objectives)는 모델이 사전에 정의된 범주(Predefined Categories)를 넘어서는 관계를 발견하도록 유도한다. 이러한 표현은 이후 상대적으로 제한된 추가 학습(Additional Training)만으로 지도 학습(Supervised Learning), 검색(Retrieval), 군집화(Clustering), 기타 다양한 작업을 지원할 수 있다.

학습된 특징 공간(Learned Feature Space)의 기하학적 특성(Geometric Properties)은 표현 재사용성에 큰 영향을 미친다. 의미 있는 유사성(Meaningful Similarities)을 보존하고, 관련 범주(Relevant Categories)를 구분하며, 중요한 구조적 관계(Structural Relationships)를 유지하는 표현은 다양한 하위 연산(Downstream Operations)을 지원할 수 있다. 과도한 압축(Excessive Compression)이나 특화(Specialization)는 미래의 작업에 필요한 정보를 제거할 수 있으므로, 불변성(Invariance)과 정보 보존(Information Preservation) 사이의 균형이 특히 중요하다.

재사용 가능한 표현은 동결된 특징 추출(Frozen Feature Extraction), 부분 미세 조정(Partial Fine-Tuning), 매개변수 효율적 적응(Parameter-Efficient Adaptation)을 통해 하위 시스템(Downstream Systems)에 통합될 수 있다. 동결된 특징 추출은 기존 특징 공간(Original Feature Space)을 보존하는 반면, 적응 메커니즘(Adaptation Mechanisms)은 특화된 요구사항(Specialized Requirements)을 수용하기 위해 표현의 선택된 부분을 수정한다. 이러한 전략은 개발자가 연산 비용(Computational Costs)과 표현 변화(Representation Changes)를 제어하면서 기존 지식을 활용할 수 있도록 한다.

컴퓨터 비전(Computer Vision)에서 재사용 가능한 시각적 표현(Reusable Visual Representations)은 이미지 분류(Image Classification), 객체 탐지(Object Detection), 의미적 분할(Semantic Segmentation), 로봇 인지(Robotic Perception)를 지원할 수 있다. 공유 시각 인코더(Shared Visual Encoder)는 객체의 외관(Object Appearance), 공간적 관계(Spatial Relationships), 환경 구조(Environmental Structures)에 대한 의미 있는 정보를 제공할 수 있다. 이후 특화된 예측 헤드(Specialized Prediction Heads)는 독립적인 시각 학습 파이프라인(Visual Learning Pipelines)을 구축하지 않고도 서로 다른 운영 목표(Operational Objectives)에 따라 이러한 표현을 해석할 수 있다.

자연어 처리(Natural Language Processing, NLP)에서 재사용 가능한 언어 표현(Reusable Language Representations)은 텍스트 분류(Text Classification), 의미 기반 검색(Semantic Retrieval), 질의응답(Question Answering), 정보 추출(Information Extraction)을 위한 공통 기반(Common Foundation)을 제공한다. 문맥적 임베딩(Contextual Embeddings)은 다양한 응용 분야에서 지속적으로 활용할 수 있는 언어적 관계(Linguistic Relationships)를 포착한다. 이러한 표현의 효과는 인코딩된 정보가 대상 환경(Target Environment)의 어휘(Vocabulary), 문맥(Context), 의미적 요구사항(Semantic Requirements)을 얼마나 적절하게 표현하는지에 따라 결정된다.

다중 모달 표현 학습(Multimodal Representation Learning)은 이미지(Images), 언어(Language), 오디오(Audio), 센서 측정값(Sensor Measurements)을 포함하는 서로 다른 정보 형태로 재사용성을 확장한다. 공유 임베딩 공간(Shared Embedding Spaces)은 서로 다른 데이터 양식(Data Modalities)에서 비롯된 관측 데이터 사이의 관계를 확립할 수 있다. 이러한 관계는 독립적으로 학습된 표현 시스템(Independently Trained Representation Systems)의 필요성을 줄이면서 교차 모달 검색(Cross-Modal Retrieval), 언어 유도 인식(Language-Guided Recognition), 다중 모달 추론(Multimodal Reasoning)과 같은 응용 분야를 지원한다.

시스템 아키텍처 관점(System Architecture Perspective)에서 재사용 가능한 표현은 특징 생성(Feature Generation)과 하위 응용 로직(Downstream Application Logic)을 분리할 수 있도록 한다. 중앙 집중형 인코더(Centralized Encoder) 또는 분산형 인코더(Distributed Encoder)는 여러 예측 모듈(Prediction Modules), 검색 서비스(Retrieval Services), 의사결정 구성 요소(Decision-Making Components)에 표준화된 임베딩(Standardized Embeddings)을 제공할 수 있다. 이러한 모듈형 구성(Modular Organization)은 중복 개발 작업(Duplicated Development Efforts)을 줄이고 하위 응용 시스템의 독립적인 유지보수(Maintenance), 평가(Evaluation), 확장(Extension)을 지원한다.

여러 시스템이 공유 특징 공간(Shared Feature Space)에 의존하는 경우 표현 버전 관리(Representation Versioning)는 필수적이다. 인코더를 갱신하면 임베딩 분포(Embedding Distributions), 유사도 관계(Similarity Relationships), 이전에 저장된 표현과의 호환성(Compatibility)이 변경될 수 있다. 버전 식별자(Version Identifiers), 통제된 마이그레이션 절차(Controlled Migration Procedures), 회귀 테스트(Regression Testing)는 표현 모델(Representation Models)이 발전하는 과정에서 이에 의존하는 응용 시스템에 감지되지 않는 장애를 발생시키지 않도록 하면서 운영 일관성(Operational Consistency)을 유지하는 데 도움이 된다.

표현 재사용성은 단일 벤치마크(Single Benchmark)의 성능으로부터 추론하는 것이 아니라 다양한 작업을 대상으로 평가해야 한다. 선형 탐색(Linear Probing), 소수 예제 학습(Few-Shot Learning), 교차 도메인 평가(Cross-Domain Evaluation), 검색 실험(Retrieval Experiments)은 전이 가능성(Transferability)에 대한 상호 보완적인 증거를 제공한다. 독립적으로 학습된 모델(Independently Trained Models)과의 비교는 재사용 가능한 표현이 정확도(Accuracy), 데이터 효율성(Data Efficiency), 연산 비용(Computational Cost), 일반화(Generalization) 측면에서 실질적인 이점을 제공하는지 판단하는 데 도움이 된다.

궁극적으로 표현 재사용성은 학습된 특징(Learned Features)을 지속적으로 발전하는 인공지능 생태계(AI Ecosystems)를 지원할 수 있는 공유 연산 자산(Shared Computational Assets)으로 전환한다. 이러한 가치는 의미적 풍부성(Semantic Richness), 일반화 능력(Generalization Capability), 적응 유연성(Adaptation Flexibility), 운영 호환성(Operational Compatibility)에 의존한다. 따라서 효과적인 표현 학습(Effective Representation Learning)은 즉각적인 예측 성능(Predictive Performance)과 함께 미래의 재사용(Future Reuse)을 고려해야 하며, 이를 통해 지속 가능하고 확장 가능한 지능형 시스템(Sustainable and Extensible Intelligent Systems)을 구축할 수 있다.

## 06.06 Foundation Model Representations

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

기반 모델 표현(Foundation Model Representations)은 광범위하고 다양한 데이터셋(Datasets)을 대상으로 수행되는 대규모 사전 학습(Large-Scale Pretraining)을 통해 획득된 내부 학습 구조(Learned Internal Structures)이다. 제한적으로 정의된 목표를 위해 개발되는 기존 모델(Conventional Models)과 달리, 기반 모델(Foundation Models)은 다양한 하위 작업(Downstream Tasks)을 지원할 수 있는 광범위하게 적용 가능한 표현(Broadly Applicable Representations)을 구축하는 것을 목표로 한다. 이러한 표현은 적응(Adaptation), 추론(Reasoning), 인지(Perception), 지능형 의사결정(Intelligent Decision-Making)을 위한 재사용 가능한 지식 기반(Reusable Knowledge Base)을 제공한다.

기반 모델 표현의 기본 원리(Fundamental Principle)는 대규모 학습(Large-Scale Learning)이 여러 응용 분야에서 공유되는 통계적 규칙성(Statistical Regularities), 의미적 관계(Semantic Relationships), 구조적 패턴(Structural Patterns)을 포착할 수 있다는 것이다. 사전 학습 과정에서 다양한 관측 데이터(Diverse Observations)를 처리함으로써 모델은 개별 예측 작업(Prediction Tasks)을 넘어서는 정보를 인코딩하는 내부 특징 공간(Internal Feature Spaces)을 개발한다. 이렇게 획득된 지식은 이후 다양한 적응 메커니즘(Adaptation Mechanisms)을 통해 접근하고 활용할 수 있다.

자기지도 학습(Self-Supervised Learning)은 기반 모델 표현을 구축하는 데 핵심적인 역할을 수행한다. 마스킹 토큰 예측(Masked Token Prediction), 자기회귀 예측(Autoregressive Prediction), 대조 학습(Contrastive Learning), 재구성 목표(Reconstruction Objectives)는 포괄적인 수동 데이터 주석(Manual Annotation) 없이 모델이 의미 있는 정보(Meaningful Information)를 획득할 수 있도록 한다. 이러한 학습 메커니즘(Learning Mechanisms)은 대규모 학습 데이터(Training Data) 내부의 문맥적 관계(Contextual Relationships)와 기반 구조(Underlying Structures)를 발견하도록 유도한다.

트랜스포머 아키텍처(Transformer Architectures)는 입력 요소(Input Elements) 사이의 문맥적 의존성(Contextual Dependencies)을 포착하는 능력을 통해 기반 모델 표현에 상당한 기여를 한다. 어텐션 메커니즘(Attention Mechanisms)은 서로 다른 토큰(Tokens), 이미지 패치(Image Patches), 기타 인코딩된 관측 데이터(Encoded Observations)의 관련성(Relevance)을 동적으로 결정한다. 연속적인 네트워크 계층(Network Layers)은 이러한 관계를 점차 복잡한 표현으로 통합하여 문맥적 이해(Contextual Understanding)와 정보 처리(Information Processing)를 지원한다.

언어 기반 모델(Language Foundation Models)에서 표현은 단어(Words), 문장(Sentences), 문서(Documents), 더욱 광범위한 의미적 개념(Semantic Concepts) 사이의 관계를 인코딩한다. 정적 단어 임베딩(Static Word Embeddings)과 달리, 문맥적 표현(Contextual Representations)은 주변 정보(Surrounding Information)와 입력 시퀀스(Input Sequence)가 의도하는 의미에 따라 변화한다. 이러한 표현은 언어 이해(Language Understanding), 텍스트 생성(Text Generation), 의미 기반 검색(Semantic Retrieval), 정보 추출(Information Extraction), 다양한 형태의 구조적 추론(Structured Reasoning)을 지원한다.

비전 기반 모델(Vision Foundation Models)은 대규모 이미지 또는 비디오 데이터(Image or Video Data)를 학습함으로써 재사용 가능한 시각적 표현(Reusable Visual Representations)을 개발한다. 내부 특징 공간은 객체의 외관(Object Appearance), 공간적 구성(Spatial Organization), 질감(Textures), 형태(Shapes), 의미적 관계를 포착할 수 있다. 사전 학습 목표(Pretraining Objective)와 아키텍처(Architecture)에 따라 이러한 표현은 이미지 분류(Image Classification), 객체 탐지(Object Detection), 분할(Segmentation), 시각적 추적(Visual Tracking), 로봇 인지(Robotic Perception)를 지원할 수 있다.

다중 모달 기반 모델(Multimodal Foundation Models)은 서로 다른 데이터 양식(Data Modalities)의 정보를 호환 가능한 특징 공간(Compatible Feature Spaces)으로 통합함으로써 표현 학습(Representation Learning)을 확장한다. 이미지, 텍스트, 오디오(Audio), 기타 관측 데이터를 대상으로 수행되는 공동 학습(Joint Training)은 모델이 의미 있는 교차 모달 관계(Cross-Modal Relationships)를 확립할 수 있도록 한다. 이러한 표현은 시각적 질의응답(Visual Question Answering), 교차 모달 검색(Cross-Modal Retrieval), 언어 유도 인지(Language-Guided Perception), 다중 모달 정보 처리(Multimodal Information Processing)를 위한 기반을 제공한다.

기반 모델 표현의 기하학적 구성(Geometric Organization)은 전이 가능성(Transferability)과 실질적인 활용성(Practical Usefulness)에 영향을 미친다. 의미적으로 관련된 관측 데이터는 임베딩 공간(Embedding Space) 내부의 인접 영역(Neighboring Regions)에 위치할 수 있으며, 의미 있는 차이는 상대적 거리(Relative Distances) 또는 방향(Directions)을 통해 반영될 수 있다. 그러나 이러한 기하학적 관계(Geometric Relationships)는 학습 목표(Training Objectives), 모델 아키텍처(Model Architecture), 표현을 추출하고 정규화하는 방법(Extraction and Normalization Methods)에 따라 달라진다.

기반 모델 표현은 다양한 적응 전략(Adaptation Strategies)을 통해 접근하고 활용할 수 있다. 동결된 특징 추출(Frozen Feature Extraction)은 사전 학습된 매개변수(Pretrained Parameters)를 보존하는 반면, 미세 조정(Fine-Tuning)은 특화된 목표(Specialized Objectives)에 따라 내부 표현(Internal Representations)을 수정한다. 매개변수 효율적 적응(Parameter-Efficient Adaptation)은 상대적으로 작은 규모의 학습 가능한 구성 요소(Trainable Components)를 도입함으로써 하위 시스템(Downstream Systems)이 기존 모델의 모든 매개변수를 갱신하지 않고도 광범위한 사전 학습 지식(Pretrained Knowledge)을 활용할 수 있도록 한다.

프롬프트 기반 학습(Prompt-Based Learning)은 모델 매개변수(Model Parameters)를 반드시 수정하지 않고도 기반 모델 표현을 활용할 수 있는 또 다른 메커니즘을 제공한다. 명령어(Instructions), 문맥적 예제(Contextual Examples), 구조화된 입력(Structured Inputs)은 추론(Inference) 과정에서 사전 학습된 정보에 접근하는 방식에 영향을 미친다. 문맥 내 학습(In-Context Learning)은 일부 모델이 제공된 예제를 통해 새로운 작업에 맞게 동작을 적응시킬 수 있도록 하지만, 이러한 능력은 모델의 학습 방식(Model Training)과 작업 특성(Task Characteristics)에 따라 달라진다.

기반 모델 표현의 확장성(Scalability)은 모델 용량(Model Capacity), 학습 데이터 다양성(Training Data Diversity), 연산 자원(Computational Resources), 최적화 목표(Optimization Objectives) 사이의 상호작용에 영향을 받는다. 대규모 모델(Larger Models)은 더욱 복잡한 관계를 인코딩할 가능성이 있지만, 매개변수 수(Parameter Counts)의 증가가 자동으로 우수한 표현 품질(Representation Quality)을 보장하는 것은 아니다. 데이터 포괄 범위(Data Coverage), 학습 안정성(Learning Stability), 아키텍처 효율성(Architectural Efficiency), 평가(Evaluation)는 여전히 필수적인 고려사항이다.

로봇공학(Robotics)과 물리적 인공지능(Physical AI)에서 기반 모델 표현은 인지(Perception), 언어 이해(Language Understanding), 공간적 추론(Spatial Reasoning), 행동 생성(Action Generation)을 연결할 수 있다. 시각적 관측 데이터(Visual Observations), 센서 측정값(Sensor Measurements), 상호작용 궤적(Interaction Trajectories)으로부터 학습된 표현은 전이 가능한 로봇 역량(Transferable Robotic Capabilities)을 지원할 수 있다. 그럼에도 불구하고 실제 물리 환경에서의 배포(Physical Deployment)는 물리적 구현체(Embodiment), 환경 동역학(Environmental Dynamics), 운영 안전 제약조건(Operational Safety Constraints)에 대한 추가적인 적응을 요구한다.

기반 모델 표현은 공유 인코더(Shared Encoders)가 여러 하위 구성 요소(Downstream Components)를 지원하는 모듈형 인공지능 아키텍처(Modular AI Architectures)의 구축도 가능하게 한다. 표준화된 임베딩(Standardized Embeddings)은 검색 시스템(Retrieval Systems), 예측 헤드(Prediction Heads), 계획 모듈(Planning Modules), 의사결정 메커니즘(Decision-Making Mechanisms)에 제공될 수 있다. 이러한 표현 생성(Representation Generation)과 응용 특화 처리(Application-Specific Processing) 사이의 분리는 중복 학습(Redundant Training)을 줄이고 확장 가능한 지능형 시스템(Extensible Intelligent Systems)의 개발을 촉진한다.

광범위한 적용 가능성(Broad Applicability)에도 불구하고 기반 모델 표현에는 중요한 한계(Limitations)가 존재한다. 학습 데이터 편향(Training Data Biases), 불충분한 도메인 포괄 범위(Insufficient Domain Coverage), 분포 변화(Distribution Shifts), 불완전한 문맥적 근거화(Incomplete Contextual Grounding)는 하위 작업의 신뢰성(Downstream Reliability)을 감소시킬 수 있다. 표현은 신뢰할 수 있는 인과관계(Causal Relationships)보다 오해를 유발하는 통계적 연관성(Statistical Associations)을 인코딩할 수 있으므로, 특화된 환경에 배포하기 전에 도메인 특화 평가(Domain-Specific Evaluation)와 검증(Validation)이 필요하다.

기반 모델 표현을 평가하기 위해서는 다양한 작업과 운영 조건(Operating Conditions)에서 표현의 효과(Effectiveness)를 검토해야 한다. 선형 탐색(Linear Probing), 소수 예제 평가(Few-Shot Evaluation), 의미 기반 검색(Semantic Retrieval), 교차 도메인 테스트(Cross-Domain Testing), 강건성 분석(Robustness Analysis)은 상호 보완적인 측정 방법(Complementary Measurements)을 제공한다. 실제 응용 분야에 적용할 기반 모델을 선택할 때는 연산 효율성(Computational Efficiency), 보정(Calibration), 표현 안정성(Representation Stability), 하위 아키텍처와의 호환성(Compatibility with Downstream Architectures)도 고려해야 한다.

궁극적으로 기반 모델 표현은 독립적인 작업 특화 학습(Isolated Task-Specific Learning)에서 재사용 가능하고 적응 가능한 지능 아키텍처(Reusable and Adaptable Intelligence Architectures)로의 전환을 확립한다. 이러한 표현의 중요성은 단순히 모델의 규모(Model Size)에 있는 것이 아니라, 광범위하게 유용한 정보를 인코딩하고 다양한 적응 전략을 통해 해당 정보에 접근할 수 있도록 하는 능력에 있다. 효과적인 활용(Effective Utilization)을 위해서는 일반 지식(General Knowledge), 특화된 요구사항(Specialized Requirements), 연산 효율성(Computational Efficiency), 운영 신뢰성(Operational Reliability) 사이의 균형을 유지해야 한다.

## 06.07 Transfer in CV and NLP [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

컴퓨터 비전(Computer Vision, CV)과 자연어 처리(Natural Language Processing, NLP)에서의 전이 학습(Transfer Learning)은 이전에 획득한 표현(Previously Acquired Representations)이 처음부터 독립적인 학습(Training from Scratch)을 수행하지 않고도 다양한 학습 목표(Learning Objectives)를 지원할 수 있음을 보여준다. 시각 데이터(Visual Data)와 언어 데이터(Linguistic Data)는 서로 다른 구조적 특성(Structural Characteristics)을 가지지만, 두 영역 모두 일반화 가능한 패턴(Generalizable Patterns), 의미적 관계(Semantic Relationships), 문맥적 정보(Contextual Information)를 포착하는 재사용 가능한 특징 공간(Reusable Feature Spaces)의 이점을 활용한다.

컴퓨터 비전에서 전이 학습은 사전 학습(Pretraining)을 통해 획득한 시각적 표현(Visual Representations)의 계층적 구성(Hierarchical Organization)을 활용한다. 신경망(Neural Networks)은 경계선(Edges), 질감(Textures), 형태(Shapes), 객체 구조(Object Structures), 공간적 관계(Spatial Relationships)를 설명하는 특징(Features)을 학습한다. 이러한 특징은 이후 특화된 시각 인식 작업(Specialized Visual Recognition Tasks)을 지원할 수 있으며, 특히 사용 가능한 대상 데이터셋(Target Dataset)이 신뢰할 수 있는 표현을 독립적으로 개발하기에 충분하지 않은 경우에 유용하다.

합성곱 신경망(Convolutional Neural Networks, CNNs)은 시각적 전이 학습(Visual Transfer Learning)을 위한 전통적인 기반을 제공한다. 대규모 이미지 분류 데이터셋(Large Image Classification Datasets)을 기반으로 사전 학습된 모델은 하위 응용 분야(Downstream Applications)를 위한 특징 추출기(Feature Extractors)로 활용될 수 있다. 기존 분류 헤드(Classification Head)를 대상 특화 예측 구성 요소(Target-Specific Prediction Component)로 교체하면 새로운 범주(Categories) 또는 운영 요구사항(Operational Requirements)에 모델을 적응시키면서 기존 시각적 지식(Visual Knowledge)을 재사용할 수 있다.

비전 트랜스포머(Vision Transformers, ViTs)는 이미지를 패치 시퀀스(Sequences of Patches)로 표현하고 어텐션 메커니즘(Attention Mechanisms)을 통해 관계를 학습함으로써 시각적 전이 학습을 확장한다. 사전 학습된 표현(Pretrained Representations)은 지역적 시각 특성(Local Visual Characteristics)과 더욱 광범위한 공간적 의존성(Spatial Dependencies)을 포착할 수 있다. 학습 목표(Training Objective)에 따라 이러한 표현은 이미지 분류(Image Classification), 객체 탐지(Object Detection), 의미적 분할(Semantic Segmentation), 기타 시각적 이해 작업(Visual Understanding Tasks)에 적응될 수 있다.

시각적 전이 학습은 의료 영상(Medical Imaging), 산업 검사(Industrial Inspection), 농업 모니터링(Agricultural Monitoring), 자율 로봇공학(Autonomous Robotics)과 같은 특화된 환경(Specialized Environments)에서 특히 중요하다. 이러한 응용 분야는 제한된 라벨링 데이터셋(Labeled Datasets)을 사용하는 경우가 많으며, 범용 학습 이미지(General-Purpose Training Images)와 상당한 차이를 보인다. 미세 조정(Fine-Tuning)과 도메인 적응(Domain Adaptation)은 사전 학습된 표현이 유용한 일반 지식(General Knowledge)을 유지하면서 특화된 시각적 특성(Specialized Visual Characteristics)을 수용할 수 있도록 한다.

자연어 처리에서 전이 학습은 대규모 텍스트 데이터 모음(Large Text Collections)으로부터 획득한 언어적 표현(Linguistic Representations)이 다양한 하위 응용 분야를 지원할 수 있도록 한다. 사전 학습된 언어 모델(Pretrained Language Models)은 구문적 구조(Syntactic Structures), 의미적 관계, 문맥적 의존성(Contextual Dependencies), 언어 사용 패턴(Patterns of Language Usage)을 포착한다. 이러한 지식은 모든 특화된 언어 처리 작업(Specialized Language Processing Tasks)에 대해 기본적인 언어 구조(Fundamental Linguistic Structures)를 독립적으로 학습해야 하는 필요성을 감소시킨다.

언어적 전이 학습(Linguistic Transfer Learning)의 초기 접근 방식은 연속적인 특징 공간(Continuous Feature Space) 내부에서 단어를 고정 벡터(Fixed Vectors)로 표현하는 정적 단어 임베딩(Static Word Embeddings)에 의존하였다. 이러한 임베딩은 유용한 의미적 유사성(Semantic Similarities)과 구문적 유사성(Syntactic Similarities)을 포착했지만, 서로 다른 문맥에서 동일한 단어가 가지는 다양한 의미를 충분히 구분하지 못했다. 문맥적 언어 표현(Contextual Language Representations)은 주변 언어 정보(Surrounding Linguistic Information)를 동적으로 통합함으로써 이러한 한계를 해결한다.

트랜스포머 기반 언어 모델(Transformer-Based Language Models)은 대규모 자기지도 사전 학습(Large-Scale Self-Supervised Pretraining)을 통해 높은 재사용성을 갖는 문맥적 표현(Contextual Representations)을 제공한다. 마스킹 언어 모델링(Masked Language Modeling, MLM)과 자기회귀 예측(Autoregressive Prediction)은 모델이 토큰(Tokens)과 시퀀스(Sequences) 사이의 관계를 학습하도록 유도한다. 이렇게 획득된 표현은 감성 분류(Sentiment Classification), 개체명 인식(Named Entity Recognition, NER), 질의응답(Question Answering), 문서 분석(Document Analysis), 의미 기반 검색(Semantic Retrieval), 언어 생성(Language Generation)을 지원할 수 있다.

컴퓨터 비전과 자연어 처리에서 사용되는 적응 전략(Adaptation Strategies)은 여러 기본 원리(Fundamental Principles)를 공유한다. 동결된 특징 추출(Frozen Feature Extraction)은 사전 학습된 표현을 보존하는 반면, 부분 미세 조정(Partial Fine-Tuning) 또는 전체 미세 조정(Full Fine-Tuning)은 대상 목표(Target Objectives)를 수용하기 위해 내부 매개변수(Internal Parameters)를 수정한다. 매개변수 효율적 방법(Parameter-Efficient Methods)은 기존 사전 학습 네트워크(Pretrained Network)의 광범위한 갱신 없이 학습 가능한 구성 요소(Trainable Components)를 도입함으로써 추가적인 유연성(Flexibility)을 제공한다.

이러한 유사성에도 불구하고 시각적 전이 학습과 언어적 전이 학습은 서로 다른 고려사항(Considerations)을 요구한다. 시각적 표현은 조명(Illumination), 관측 시점(Viewpoint), 해상도(Resolution), 공간적 구성(Spatial Organization)의 변화를 수용해야 하는 경우가 많지만, 언어적 표현은 어휘 변화(Vocabulary Variation), 문법적 구조(Grammatical Structure), 모호성(Ambiguity), 문맥적 의미(Contextual Meaning)를 처리해야 한다. 효과적인 전이(Effective Transfer)는 각 데이터 양식(Modality)과 하위 작업(Downstream Task)에 관련된 정보를 보존하는 능력에 의존한다.

다중 모달 기반 모델(Multimodal Foundation Models)은 공유 표현 공간(Shared Representation Spaces)을 통해 컴퓨터 비전과 자연어 처리를 점차 긴밀하게 연결하고 있다. 이미지와 텍스트 쌍(Paired Images and Text)을 활용한 대조 학습(Contrastive Learning)은 모델이 시각적 관측 데이터(Visual Observations)를 언어적 설명(Linguistic Descriptions)과 연관시킬 수 있도록 한다. 이러한 전이 가능한 표현(Transferable Representations)은 제로샷 이미지 분류(Zero-Shot Image Classification), 교차 모달 검색(Cross-Modal Retrieval), 시각적 질의응답(Visual Question Answering), 언어 유도 로봇 인지(Language-Guided Robotic Perception)를 지원한다.

시각적 전이 학습의 실제 구현(Practical Implementation)에서는 기존 분류 헤드가 제거된 사전 학습 이미지 인코더(Pretrained Image Encoder)를 사용할 수 있다. 초기에는 인코더를 동결된 상태(Frozen State)로 유지하면서 대상 이미지(Target Images)를 기반으로 새로운 예측 헤드(Prediction Head)를 학습한다. 이후 선택된 인코더 계층(Selected Encoder Layers)은 감소된 학습률(Reduced Learning Rate)을 사용하여 미세 조정될 수 있으며, 이를 통해 모델은 사전 학습된 특징(Pretrained Features)의 불필요한 변경을 제한하면서 대상 특화 인식(Target-Specific Recognition) 성능을 향상시킬 수 있다.

이에 대응하는 자연어 처리 구현(Natural Language Processing Implementation)에서는 사전 학습된 토크나이저(Pretrained Tokenizer)와 트랜스포머 인코더(Transformer Encoder)를 사용하여 대상 텍스트(Target Text)로부터 문맥적 표현을 생성할 수 있다. 이러한 표현은 작업 특화 분류 헤드(Task-Specific Classification Head) 또는 예측 헤드에 제공된다. 데이터셋 규모(Dataset Size)와 연산 자원(Computational Resources)에 따라 인코더는 동결된 상태로 유지되거나 선택적 미세 조정(Selective Fine-Tuning)을 수행할 수 있으며, 어텐션 마스크(Attention Masks)와 전처리(Preprocessing)는 일관된 방식으로 처리되어야 한다.

두 영역에서 전이 학습을 평가(Evaluation)하기 위해서는 무작위 초기화(Random Initialization)로부터 학습된 모델과의 통제된 비교(Controlled Comparisons)가 필요하다. 동결된 특징 추출, 부분 미세 조정, 전체 미세 조정은 비교 가능한 실험 조건(Comparable Experimental Conditions)에서 검토되어야 한다. 예측 성능(Predictive Performance), 데이터 효율성(Data Efficiency), 학습 시간(Training Time), 연산 요구량(Computational Requirements), 강건성(Robustness), 일반화(Generalization)는 전이된 표현(Transferred Representations)의 효과를 입증하는 상호 보완적인 증거(Complementary Evidence)를 제공한다.

궁극적으로 컴퓨터 비전과 자연어 처리에서의 전이 학습은 재사용 가능한 인공지능 시스템(Reusable AI Systems)을 개발하기 위한 공통 아키텍처 원리(Common Architectural Principle)를 확립한다. 전이 학습의 효과는 표현 품질(Representation Quality), 원천-대상 호환성(Source-Target Compatibility), 적응 전략(Adaptation Strategies), 체계적인 평가(Systematic Evaluation)에 의존한다. 시각적 표현과 언어적 표현의 통합(Integration)은 이러한 원리를 다중 모달 지능(Multimodal Intelligence)과 체화형 인공지능(Embodied AI)으로 더욱 확장한다.
