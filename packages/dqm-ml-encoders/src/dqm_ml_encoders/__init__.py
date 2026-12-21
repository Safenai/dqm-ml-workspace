"""DQM ML Encoders package: encoders that turn columns or texts into vectors.

Each encoder is a features processor configured in one job: ``pca`` applies
inline PCA parameters, ``tsne`` places rows on a pickled openTSNE map, and
``text_tokens`` counts the tokens of a text column over a tokenizer's
vocabulary and ``text_hashing`` hashes its n-grams; ``fourier`` gives the
magnitudes of the first Fourier coefficients of time Series Samples. The ``angle`` transform
writes the sine and the cosine of angle columns, and ``series_features``
summarizes the channels of time Series Samples. dqm-ml fits nothing: the
parameters, map and tokenizer come from the user. The package installs its
libraries (openTSNE, scikit-learn, tokenizers): there are no extras.
"""

from dqm_ml_encoders.features.angle import AngleProcessor
from dqm_ml_encoders.features.fourier import FourierProcessor
from dqm_ml_encoders.features.pca import PcaEncoderProcessor
from dqm_ml_encoders.features.series_features import SeriesFeaturesProcessor
from dqm_ml_encoders.features.text_hashing import TextHashingProcessor
from dqm_ml_encoders.features.text_tokens import TextTokensProcessor
from dqm_ml_encoders.features.tsne import TsneEncoderProcessor

__all__ = [
    "AngleProcessor",
    "FourierProcessor",
    "PcaEncoderProcessor",
    "SeriesFeaturesProcessor",
    "TextHashingProcessor",
    "TextTokensProcessor",
    "TsneEncoderProcessor",
]
