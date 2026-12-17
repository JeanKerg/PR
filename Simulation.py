import numpy as np
from scipy.stats import invweibull, norm
from statsmodels.distributions.copula.api import GumbelCopula, CopulaDistribution
import openturns as ot
import matplotlib.pyplot as plt
import time
debut = time.perf_counter()

# 1. Paramètres
distribution_init = "frechet"    # Distribution : pareto, cauchy ou frechet
d = 2                           # Dimension

# Paramètres selon la distribution choisie
if distribution_init == "pareto":
    n = 1000
    m = 5000
    k = 100
    scale = 1e-3
    gamma1_true = 0.25    # EVI cible
    gamma2_true = 0.5     # EVI source
    theta_gumbel = 10    # Tester theta = 10 et 1.4
else:
    n = 500
    m = 1000
    k = 50
    gamma1_true = 1      # EVI cible pour Cauchy et Fréchet
    gamma2_true = 1
    theta = 0.3          # Cas frechet

def simulation(n,m,k, theta=0.3, gamma1_true=1, gamma2_true=1) :
    k_plus = int(k * (n + m) / n)   # Nombre d'extrêmes pour n+m tel que beta = 1
    N_sim = 10000  # Nombre de simulations
    n_R = 100000   # Taille de l'échantillon pour R(1,1)
    k_R = int(0.1 * n_R) # k adapté à n_R pour la formule 8 p556
    # Cauchy 
    s = 0.5           # Paramètre de dépendance
    r = 0
    print(gamma1_true)
    print(gamma2_true)

    # 2. Distribution
    if distribution_init == "frechet" :
        margin1 = invweibull(c=1/gamma1_true)
        margin2 = invweibull(c=1/gamma2_true)
        copula = GumbelCopula(1/theta, d)                       # Copule de Gumbel équivalent à la dépendance logistique
        distribution = CopulaDistribution(copula, [margin1] + [margin2]*(d-1))   # On construit la distribution jointe 

    elif distribution_init == "cauchy" :
        # La loi de Cauchy est une loi de Student avec 1 degré de liberté
        if d == 2 : 
            S = ot.CorrelationMatrix(2, [
                1, s, 
                s, 1])
        if d == 3 : 
            S = ot.CorrelationMatrix(3, [
                1, s, s,
                s, 1, r,
                s, r, 1])
        # Student(degré de liberté, centre, dispersion, dépendance)
        distribution = ot.Student(1, np.zeros(d), np.ones(d), S)    

    elif distribution_init == "pareto" :
        if d != 2 :
            raise ValueError("Pareto est prévu pour d = 2")
        margin1 = ot.Pareto(scale, 1/gamma1_true)
        margin2 = ot.Pareto(scale, 1/gamma2_true)
        copula = ot.GumbelCopula(theta_gumbel)
        distribution = ot.JointDistribution([margin1, margin2], copula)

    else:
        raise ValueError("Le mode doit être 'cauchy' ou 'frechet'.")

    # 3. Fonction de l'estimateur de Hill
    def hill_estimator(data, k_val):
        # Calcule l'estimateur de Hill sur les k_val plus grandes valeurs.
        sorted_data = np.sort(data)
        threshold = sorted_data[-k_val - 1] # Seuil X(n-k)
        extremes = sorted_data[-k_val:]     # Les k valeurs au-dessus du seuil
        return np.mean(np.log(extremes) - np.log(threshold))

    # 4. Simulation
    gamma1_results = np.zeros(N_sim)    # Listes pour stocker les résultats des 10 000 simulations
    gamma_adapted_results = np.zeros(N_sim)
    R12_results = np.zeros(N_sim)
    R13_results = np.zeros(N_sim)
    R23_results = np.zeros(N_sim)
    nb_rejets = 0

    for i in range(N_sim):
        # A. Génération des données
        if distribution_init == "cauchy" : 
            ot.RandomGenerator.SetSeed(i+1)                                 # On fixe la graine
            sample_large = np.array(distribution.getSample(4 * (n + m)))    # On génère beaucoup plus d'observations que nécessaire
            sample_large = sample_large[np.all(sample_large > 0, axis=1)]   # On conserve uniquement les observations du premier quadrant
            if len(sample_large) < n + m :                                  # Vérification du nombre d'observations
                raise ValueError("Pas assez d'observations positives.")
            sample_n = sample_large[:n]                                     # On récupère les n premières observations pour l'échantillon initial
            sample_m = sample_large[n:n+m, 1:]                              # On récupère les m observations supplémentaires de Y et Z
        
        elif distribution_init == "pareto":
            ot.RandomGenerator.SetSeed(i+1)
            sample = np.array(distribution.getSample(n+m))
            sample_n = sample[:n]
            sample_m = sample[n:, 1:]

        else : 
            sample = distribution.rvs(nobs=n+m, rng=i+1)                    # On génère n+m observations et on fixe la graine
            sample_n = sample[:n]                                           # On prend les n premières lignes
            sample_m = sample[n:, 1:]                                       # On prend les lignes après n, pour les colonnes de Y et Z
        
        X_n = sample_n[:, 0]                           # Les X1, ..., Xn
        Y_n = sample_n[:, 1]                           # Les Y1, ..., Yn
        if d == 3 : 
            Z_n = sample_n[:, 2]

        # Fusion pour avoir l'échantillon total Y1, ..., Ym
        Y_n_m = np.concatenate((Y_n, sample_m[:, 0]))
        if d == 3 : 
            Z_n_m = np.concatenate((Z_n, sample_m[:, 1]))
        
        # B. Calcul des estimateurs de base
        gamma1 = hill_estimator(X_n, k)
        gamma2 = hill_estimator(Y_n, k)
        if d == 3 : 
            gamma3 = hill_estimator(Z_n, k)
        gamma2_plus = hill_estimator(Y_n_m, k_plus)
        if d == 3 :
            gamma3_plus = hill_estimator(Z_n_m, k_plus)
        
        # C. Calcul empirique des copule de queue R(1,1) chapeau
        seuils = np.sort(sample_n, axis=0)[-k - 1, :]       # On trie chaque colonne de sample_n et on détermine les seuils pour les k plus grandes valeurs
        depasse = sample_n > seuils                         # On crée un tableau True/False
        R12_hat = np.sum(depasse[:, 0] & depasse[:, 1]) / k # On applique la formule 8
        if d == 3 : 
            R13_hat = np.sum(depasse[:, 0] & depasse[:, 2]) / k
            R23_hat = np.sum(depasse[:, 1] & depasse[:, 2]) / k
        
        # D. Le nouvel estimateur adapté (p561 et 562)
        if d == 2 : 
            gamma_adapted = gamma1 + (gamma1 / gamma2_plus) * R12_hat * (gamma2_plus - gamma2)

        else : 
            denom = 1 - R23_hat**2  # Le dénominateur ne doit pas être nul
            if denom == 0 : 
                nb_rejets += 1
                continue  # On ignore cette simulation et on passe à la suivante
            coeff2 = (R12_hat - R13_hat * R23_hat) / denom
            coeff3 = (R13_hat - R12_hat * R23_hat) / denom
            gamma_adapted = (gamma1 + (gamma1 / gamma2_plus) * coeff2 * (gamma2_plus - gamma2) + (gamma1 / gamma3_plus) * coeff3 * (gamma3_plus - gamma3))
        
        # E. Stockage
        j = i - nb_rejets # Rejet : j est l'indice de stockage des simulations acceptées, pour ne pas rien avoir à certains indices
        gamma1_results[j] = gamma1
        gamma_adapted_results[j] = gamma_adapted
        R12_results[j] = R12_hat
        if d == 3 : 
            R13_results[j] = R13_hat
            R23_results[j] = R23_hat

    # F. Rejet
    N_valides = N_sim - nb_rejets
    gamma1_results = gamma1_results[:N_valides]
    gamma_adapted_results = gamma_adapted_results[:N_valides]
    R12_results = R12_results[:N_valides]
    R13_results = R13_results[:N_valides]
    R23_results = R23_results[:N_valides]
    """if nb_rejets > 0 :
        print(f"Simulations rejetées   : {nb_rejets} sur {N_sim}")"""

    # 5. Analyse des résultats
    var_classique = np.var(gamma1_results)
    var_adapte = np.var(gamma_adapted_results)

    mse_classique = np.mean((gamma1_results - gamma1_true)**2)    # gamma1_true = 1 pour Cauchy et logistique
    mse_adapte = np.mean((gamma_adapted_results - gamma1_true)**2)

    reduction_variance = (1 - (var_adapte / var_classique)) * 100 # Calcul de pourcentage classique
    reduction_mse = (1 - (mse_adapte / mse_classique)) * 100
    return var_classique, var_adapte, reduction_variance, reduction_mse
    
    """
    print(f"Variance Hill classique   : {var_classique:.5f}")
    print(f"Variance Hill adapté      : {var_adapte:.5f}")
    print(f"--> Réduction de variance : {reduction_variance:.1f} %")
    print(f"--> Réduction du MSE      : {reduction_mse:.1f} %")
    print(f"--> R12(1,1) moyen        : {np.mean(R12_results):.2f}")
    if d == 3 : 
        print(f"--> R13(1,1) moyen        : {np.mean(R13_results):.2f}")
        print(f"--> R23(1,1) moyen        : {np.mean(R23_results):.2f}")

    fin = time.perf_counter()
    print(f"Temps d'exécution  : {fin - debut:.2f} secondes")

    # 6. Normalité asymptotique pour d = 2
    if d == 2 : 
        Z = np.sqrt(k) * (gamma_adapted_results - gamma1_true)    # Formule du corollaire 2.2
        
        # A. Génération des n_R échantillons pour R(1,1)
        if distribution_init == "cauchy":
            ot.RandomGenerator.SetSeed(N_sim+1)
            sample_R = np.array(distribution.getSample(9 * n_R))
            sample_R = sample_R[np.all(sample_R > 0, axis=1)]
            if len(sample_R) < n_R:
                raise ValueError("Pas assez d'observations positives.")
            sample_R = sample_R[:n_R]   # On garde seulement n_R observations
        elif distribution_init == "pareto":
            ot.RandomGenerator.SetSeed(N_sim+1)
            sample_R = np.array(distribution.getSample(n_R))
        else:
            sample_R = distribution.rvs(nobs=n_R, rng=N_sim+1)

        # B. Estimation de R(1,1)
        seuils_R = np.sort(sample_R, axis=0)[-k_R-1, :]
        depasse_R = sample_R > seuils_R
        R_11 = np.sum(depasse_R[:, 0] & depasse_R[:, 1]) / k_R
        sigma2 = gamma1_true**2 * (1 - (m/(n+m)) * R_11**2)        # Formule du corollaire 2.2 p557 avec (5), cf notes

        # C. Affichage
        plt.hist(Z, 50, density=True, label="Simulation")
        x = np.linspace(min(Z), max(Z), 200)
        plt.plot(x, norm.pdf(x, 0, np.sqrt(sigma2)), label="Loi normale théorique")     # On compare avec la densité théorique
        plt.title("Normalité asymptotique (d=2)")
        plt.legend()
        print(f"R(1,1) estimé      : {R_11:.2f}")
        print(f"Moyenne empirique  : {np.mean(Z):.2f}")
        print(f"Variance empirique : {np.var(Z):.4f}")
        print(f"Variance théorique : {sigma2:.4f}")
        plt.show()"""

n = 1000
k = 100
m = 1000
resultat_reduction_var = []
resultat_reduction_mse = []
m_liste = [100, 500, 1000, 2000, 5000, 10000, 15000, 20000, 25000, 30000]
k_liste = [10, 25, 50, 100, 150, 200, 300]
n_liste = [500, 1000, 2000, 5000, 10000, 15000, 20000]
theta_liste = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
gamma1_liste = [0.1, 1]
gamma2_liste = [0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2]

for gamma1_true in gamma1_liste :
    difference = []
    resultat_reduction_var = []
    resultat_reduction_mse = []
    couleur = "tab:blue" if gamma1_true == 0.1 else "tab:orange"
    for gamma2_true in gamma2_liste :
        var_classique, var_adapté, reduction_var, reduction_mse = simulation(n, m, k, theta, gamma1_true, gamma2_true)
        print(f"gamma1 = {gamma1_true} | gamma2 = {gamma2_true} | Réduction de variance : {reduction_var:.2f} %")
        difference.append(gamma2_true - gamma1_true)
        resultat_reduction_var.append(reduction_var)
        resultat_reduction_mse.append(reduction_mse)
    plt.plot(difference, resultat_reduction_var, "s-", color=couleur, label=f"Variance gamma1 = {gamma1_true}")
    plt.plot(difference, resultat_reduction_mse, "o--", color=couleur, label=f"MSE gamma1 = {gamma1_true}")
plt.xlabel("gamma2 - gamma1")
plt.ylabel("Réduction de Variance (%)")
plt.title("Influence des variations d'EVI (n=1000 k=100, m=1000)")
plt.legend()
plt.grid()
plt.show()

"""
m_liste = [500, 1000, 2000, 5000, 10000, 15000, 20000, 25000]
n_liste = [500, 1000, 2000, 5000, 10000, 15000, 20000, 25000]
tableau = []

for n in n_liste:
    ligne = []
    k = int(0.1*n)
    for m in m_liste:
        var_classique, var_adapte, reduction_var, reduction_mse = simulation(n, m, k, 0.3)
        ligne.append(reduction_var)
    tableau.append(ligne) # Ligne complète pour un k donné

plt.imshow(tableau, cmap="Reds", origin="lower") # Origin = lower permet de mettre les k par ordre croissant sur la heatmap
plt.colorbar(label="Réduction de variance (%)")
plt.xticks(range(len(m_liste)), m_liste) # Les colonnes de la heatmap sont les valeurs de m_liste
plt.yticks(range(len(n_liste)), n_liste) # Les lignes de la heatmap sont les valeurs de k_liste
plt.xlabel("m")
plt.ylabel("n")
plt.title("Influence croisée de m et n [k=0.1*n]")
plt.show()"""
