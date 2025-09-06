import numpy as np

def bin_coef(k, s):
  return np.math.factorial(k)/(np.math.factorial(s)*np.math.factorial(k-s))

def get_M(k):
  M = np.zeros((k,k))
  for s in range(k):
    for n in range(k):
      M[s,n] = bin_coef(k-1, n)/np.math.factorial(k-1) * np.sum([(-1)**(l-s) * bin_coef(k, l-s) * (k-1-l)**(k-1-n) for l in range(s,k)])

  return M

def get_C(k):
  M = get_M(k)
  C = np.zeros((k,k))
  for j in range(k):
    for n in range(k):
      C[j,n] = np.sum([M[s,n] for s in range(j,k)])

  return C

def main():
  print(get_C(6))

if __name__=="__main__":
  main()