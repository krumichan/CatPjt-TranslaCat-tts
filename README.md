# TranslaCat TTS

소설과 언어학습이 공유하는 음성 작업 API입니다. 소설은 24kbps 모노 Opus, 언어학습은 24kHz 모노 WAV를 사용합니다. 작업 멱등성, 우선순위, 보관·삭제와 공급자 경계를 서비스가 관리합니다.

- 기술 스택 Python · FastAPI · MySQL

## 로컬 실행

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests
python -m translacat_tts.service
```

MySQL을 사용하려면 `TTS_STORAGE=mysql`과 `TTS_DB_*`, `TTS_FINGERPRINT_KEY_HEX`를 설정하고 스키마 전용 자격으로 `python -m translacat_tts.migrate`를 실행합니다. 소비자 토큰은 `TTS_LL_TOKEN`과 `TTS_NOVEL_TOKEN`으로 각각 공급합니다. 개발·검증에는 합성 데이터와 전용 자격을 사용합니다.

## 검증 상태

맥미니에서 MySQL 재시작 복구, 모의 배치 395건의 우선순위, 24kbps Opus와 24kHz WAV를 확인했습니다. 실제 CUDA Qwen의 지연은 대상 환경에서 측정합니다. 도쿄 운영 이전은 Linux amd64 12GB와 실제 공급자·저장소 검증을 통과한 뒤 진행합니다.

[TranslaCat 공통 문서](https://github.com/KrumiChan/CatPjt-TranslaCat-docs)
