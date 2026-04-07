# Lancement des différents algorithmes de filtres

Pour lancer un filtre, il faut vous placer dans le dossier du filtre, puis faire le make. <br>
Si vous souhaitez compiler la version CPU, ça sera ```make main``` sinon ```make main-cu``` pour la version GPU.  <br>
Vous pouvez aussi faire ```make all``` pour compiler les deux versions.

Pour lancer, faite ```./out [chemin vers l'image]``` pour la version CPU et ```./out-cu [chemin vers l'image]``` pour la version GPU. <br>
Les différents chemins sont : 
- ../in-small.jpg (240x240)
- ../in.jpg (1920x1200)
- ../in-big.jpg (4000x4000)

Note : L'algorithme d'image embossing est celui sur lequel on a expérimenté toutes les améliorations, il y a donc des règles de builds en plus
- main-opti : Utilisation des méthodes d'OpenCV pour la convolution (l'executable est out-opti)
- main-opti-full : Utilisation des méthodes d'OpenCV pour la convolution + chargement de l'image directement en niveau de gris (l'executable est out-opti-full)
- main-cu-opti : Chargement de l'image directement en niveau de gris (l'executable est out-cu-opti) <br>
```make all``` compile toutes les versions

Note 2 : La version GPU de LoG ne fonctionne pas malgré tous nos efforts.
