import sentencepiece as spm
import pandas as pd

# Load your dataset
data = pd.read_csv('data/ewe_eng_combined_no_na.csv')  # Adjust to your actual data format

# Combine Ewe and English texts for training
with open('combined_text.txt', 'w', encoding='utf-8') as f:
    for ewe_text, eng_text in zip(data['Ewe'], data['English']):
        f.write(ewe_text + '\n')
        f.write(eng_text + '\n')

# Train SentencePiece model
spm.SentencePieceTrainer.train(
    input='combined_text.txt',
    model_prefix='model/ewe_eng_tokenizer',
    vocab_size=8000,
    character_coverage=1.0,
    model_type='bpe',
    user_defined_symbols=['<sep>', '<cls>', '<mask>', '<en-ee>', '<ee-en>'],  # Added direction tokens
    pad_id=3,
    unk_id=4,
    bos_id=5,
    eos_id=6,
    pad_piece='<pad>',
    unk_piece='<unk>',
    bos_piece='<s>',
    eos_piece='</s>'
)

if __name__ == "__main__":
  # Test the tokenizer
  sp = spm.SentencePieceProcessor()
  sp.load('model/ewe_eng_tokenizer.model')

  # Test direction tokens
  print("Testing direction tokens:")
  print("<en-ee> token id:", sp.piece_to_id("<en-ee>"))
  print("<ee-en> token id:", sp.piece_to_id("<ee-en>"))

  # Example usage with direction tokens
  ewe_text = "To vovo na asiɖeɖe ɖe go ŋu la, mɔnu bubu si wozãna tsɔ wɔa gbe wu"
  ewe_tokens = sp.encode_as_pieces("<ee-en> " + ewe_text)
  print("\nEwe->English Tokens:", ewe_tokens)

  eng_sentence = "Apart from hand weeding, what other method used to weed maize"
  eng_tokens = sp.encode_as_pieces("<en-ee> " + eng_sentence)
  print("English->Ewe Tokens:", eng_tokens)