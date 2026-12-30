// Short chat words people really send. [id, English, Malay, mood]
export const CAPTIONS = [
  ['morning', 'Good morning!', 'Selamat pagi!', 'sweet'], ['otw', 'On my way!', 'OTW!', 'busy'], ['thanks', 'Thank you!', 'Terima kasih!', 'sweet'], ['hungry', 'Feed me?', 'Lapar…', 'cheeky'],
  ['nope', 'Nope.', 'Tak nak.', 'cheeky'], ['love', 'Love you!', 'Sayang awak!', 'sweet'], ['sorry', 'Sorry…', 'Maaf ya…', 'soft'], ['haha', 'Haha!', 'Haha!', 'cheeky'], ['night', 'Good night', 'Selamat malam', 'soft'],
  ['yes', 'Yes!', 'Boleh!', 'busy'], ['where', 'Where are you?', 'Kat mana?', 'busy'], ['miss', 'Miss you', 'Rindu!', 'soft'], ['letsgo', "Let's go!", 'Jom!', 'busy'], ['ohno', 'Oh no!', 'Alamak!', 'cheeky'],
  ['bday', 'Happy birthday!', 'Selamat hari jadi!', 'sweet'], ['busy', 'Busy now', 'Sibuk ni', 'cheeky'], ['wait', 'Wait for me', 'Tunggu jap', 'soft'], ['ok', 'OK!', 'OK!', 'busy'],
].map(([id, en, ms, mood]) => ({ id, en, ms, mood }));
export const say = (id, lang) => CAPTIONS.find(c => c.id === id)?.[lang] ?? '';
