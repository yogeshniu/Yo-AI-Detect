.PHONY: test demo eval

test:
	PYTHONPATH=src python -m unittest discover -s tests -v

demo:
	PYTHONPATH=src python -m yodetect.cli analyze examples/ai/ai_1.txt

eval:
	PYTHONPATH=src python -m yodetect.cli eval --human examples/human --ai examples/ai
