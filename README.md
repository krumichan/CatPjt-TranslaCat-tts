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

## 소비자와 음성 설정

`TTS_CONSUMERS`에 `ll`, `novel` 중 사용할 이름만 쉼표로 구분해 지정합니다. 생략하면 기존처럼 두 토큰이 필요합니다. 빈 목록, 미등록 명칭, 중복 토큰은 허용하지 않습니다. 소설이 비활성이면 소설 전용 일괄 접수 경로도 등록하지 않습니다.

LL과 소설은 각각 `TTS_LL_VOICES`, `TTS_NOVEL_VOICES`를 생략할 때만 `TTS_VOICES`를 상속합니다. 공용 표본율 `TTS_WAV_RATE`의 기본값은 24000Hz이고 허용 범위는 8000~48000Hz입니다. 새 설정과 소비자 목록을 모두 생략해야 `TTS_LL_WAV_RATE`를 사용합니다. 이전 값이 기본값과 다르면 명시 등록 전에 같은 값으로 옮겨 출력과 캐시 프로필을 유지하세요.

전환 전 대기 작업과 실행 중인 요청을 확인하세요. 비활성 소비자나 허용에서 제외된 음성은 재기동 후 공급자로 보내지 않습니다. MySQL은 기존 갱신 연결과 필요할 때 여는 상태·음성 조회 연결을 합해 인스턴스당 최대 세 연결을 사용합니다.

## 검증 상태

맥미니에서 MySQL 재시작 복구, 모의 배치 395건의 우선순위, 24kbps Opus와 24kHz WAV를 확인했습니다. 실제 CUDA Qwen의 지연은 대상 환경에서 측정합니다. 도쿄 운영 이전은 Linux amd64 12GB와 실제 공급자·저장소 검증을 통과한 뒤 진행합니다.

[TranslaCat 공통 문서](https://github.com/KrumiChan/CatPjt-TranslaCat-docs)
