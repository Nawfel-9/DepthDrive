/** French labels for the figures. The build stops if a label has no translation. */
export const labels: Record<string, string> = {
  'Find the objects': 'Trouver les objets', 'Estimate relative depth': 'Estimer la profondeur relative', 'Place them in meters': 'Les placer en mètres',
  'YOLO11 outlines and follows them': 'YOLO11 les détoure et les suit', 'bright = near, no unit': 'clair = proche, sans unité', 'the person gives the scale': 'la personne donne l’échelle',
  'One ordinary camera replaces a pair of cameras or a laser sensor.': 'Une caméra ordinaire remplace une paire de caméras ou un capteur laser.',
  '1.75 m': '1,75 m', image: 'image', lens: 'objectif', 'height in pixels gives the distance': 'la hauteur en pixels donne la distance',
  'distance shown, m': 'distance affichée, m', 'true distance, 20 m': 'vraie distance, 20 m', '62 m: default scale, before any calibration': '62 m : échelle par défaut, avant tout étalonnage',
  'time since a person entered the picture': 'temps depuis l’arrivée d’une personne dans l’image',
  'The person is not 1.75 m tall': 'La personne ne mesure pas 1,75 m', 'real height, m': 'taille réelle, m', 'car at 20 m, distance shown': 'voiture à 20 m, distance affichée',
  'The depth model has an offset': 'Le modèle de profondeur a un décalage', 'person at 8 m': 'personne à 8 m', 'true distance, m': 'vraie distance, m',
  'Half a second at 15 km/h': 'Une demi-seconde à 15 km/h', 'moves 2 pixels on screen': 'avance de 2 pixels', 'but 2 m on the road': 'mais de 2 m sur la route',
  'Counting pixels, it looks parked.': 'En pixels, elle semble garée.', 'The program now compares positions in meters.': 'Le programme compare maintenant des mètres.',
  'Speed shown, km/h': 'Vitesse affichée, km/h', 'exact depth': 'profondeur exacte', 'depth with 2% noise': 'profondeur bruitée à 2 %',
};
export const same = /^(?:[a-c]|[HZfh]|Z = f · H \/ h|\d+ m|\d+ s|30 km\/h)$/;
export const patterns: [RegExp, string][] = [];
export const altFr: Record<number, string> = {
  1: 'Une scène de route avec une personne et une voiture. Le programme détoure les deux, estime la profondeur de chaque pixel et les place sur une carte avec distance et vitesse.',
  2: 'Une personne de taille connue vue par une caméra. Des triangles semblables relient sa hauteur en pixels à sa distance.',
  3: 'L’estimation part de 62 mètres et se stabilise près des 20 mètres réels en environ une seconde et demie.',
  4: 'À gauche, une personne plus grande ou plus petite que 1,75 m décale toutes les distances. À droite, un décalage du modèle de profondeur rapproche les objets lointains.',
  5: 'À gauche, une voiture qui passe de 30 à 28 mètres change à peine à l’écran. À droite, les vitesses mesurées rejoignent les vraies en environ une seconde.',
};
