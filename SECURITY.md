# Politica de Seguranca (SECURITY)

Nao publique vulnerabilidades nao corrigidas em Issues abertas.
Reporte de forma privada via:

- GitHub Security Advisories em `https://github.com/calvinsiost/prometheus_open/security/advisories/new`
- E-mail: `contato@ecbyts.com` (assunto: `[SECURITY] prometheus_open`)

## Escopo Prioritario

- Quebra de isolamento de particao ou garantia `DFree(D) = 0.0` em `ecbt_vcm/`;
- Falhas de seguranca de memoria, validacao obrigatoria `--expected-sha256`, eliminacao de TOCTOU (`io.BytesIO`) ou carregamento seguro (`weights_only=True`) em `ecbt_runtime_rs/`;
- Bypasses de avaliacao segura em `ecbt_ai/solver_engine.py`, `boolean_circuit_solver.py` ou `verifier_registry.py`.

Nunca envie credenciais reais ou dados pessoais (PII) em relatorios.
