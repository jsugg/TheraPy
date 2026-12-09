"""Only what the server touches: the sentence splitter pipecat uses on replies.

`nltk` ships no stubs. Described is the one call the start-up warm-up makes and
the class the sentence-model observer wraps, not the toolkit.
"""

from nltk.tokenize import sent_tokenize as sent_tokenize
