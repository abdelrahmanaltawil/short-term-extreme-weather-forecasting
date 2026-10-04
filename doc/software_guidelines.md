# Software guidelines

Code is clean when it can be understood easily by everyone on the team, and read and
extended by a developer other than its author. Understandability brings readability,
changeability, extensibility and maintainability. Every project made from this
template follows these guidelines; reviews are judged against them, and `AGENTS.md`
holds AI coding assistants to the same rules.

Two ideas organise everything below:

1. **Organise code by its reason to change, and keep what changes together in one
   place.** Cohesion decides how code is grouped — not how short a function is.
2. **Simpler is always better.** Structure is added when it solves a problem you
   have, never in anticipation of one.

## 1. General rules

- **Follow standard conventions.** PEP 8, Google-style docstrings, one formatter and
  linter for the whole tree (`ruff.toml`). Style is settled by the tool, never in a
  review.
- **Keep it simple.** Reduce complexity as much as possible. The measure of a design
  is how easy the next change is, not how many patterns it uses.
- **Boy-scout rule.** Leave the code cleaner than you found it: fix the misleading
  name or the stale comment you passed on the way to your change.
- **Always find the root cause.** A symptom patched in three places is three bugs
  waiting; find where the wrong value is first produced and fix it there.
- **Know the smells.** Rigidity (a small change cascades), fragility (one change
  breaks many places), immobility (nothing can be reused elsewhere), needless
  complexity, needless repetition, opacity (hard to understand). Each one is a
  reason to restructure before adding more.

## 2. Design: cohesion before smallness

Well-meant "clean code" often makes designs worse: small classes and short methods
everywhere, an abstraction on top of every operation, patterns applied by checklist.
The result looks tidy and is hard to change, because the pieces were cut by size
rather than by behaviour. The rules below are how to avoid that.

- **Organise by reason to change.** Ask what would change together — the definition
  of a report, the source of the data, the way results are exported — and put each
  of those in one place. Things that change for different reasons are separated;
  things that change for the same reason stay together, even if that makes a
  function long.
- **Make the pipeline explicit.** The entry point calls the steps by name — load,
  process, summarise, export — and holds their results:

  ```python
  def main() -> None:
      config = ReportConfig(country="NL", minimum_revenue=50.0)
      data = load_data(Path("sales.csv"), config)
      summary = summarize(data, config)
      export_stdout(summary)
      export_file(summary, Path("report.txt"))
  ```

  A single `run()` that loads, filters, aggregates and exports internally hides
  every decision and does the work again for every output. With the pipeline
  explicit, the caller controls the order, reuses the loaded data, and adds a new
  export by writing one function.
- **Keep configurable data at the top.** Settings that travel together are one
  frozen dataclass with sensible defaults, built in the entry point and passed down.
  Prevent over-configurability: a setting that cannot change the result is not a
  setting, and a placeholder "for future options" is clutter.
- **Abstraction only where it clarifies behaviour or lets you swap an
  implementation.** A protocol with one implementation, a container that only
  constructs an object the caller could construct itself, a class whose only method
  is `run`, a module of functions that merely forward to other functions — none of
  these solve a problem. Delete them rather than tidy them. Dependency injection
  means passing collaborators in as arguments; it does not require a framework.
- **Put behaviour on the data it describes.** A summary knows how to render itself
  (`Summary.to_text()`, `Summary.to_json()`); an exporter then takes a summary and a
  destination and nothing else. Prefer dedicated value objects to bundles of
  primitives when a concept is passed around as a unit.
- **Business rules in one readable place.** The conditions that decide whether a
  record counts live in one function (`is_valid(row) -> bool`), not scattered
  through a loop. Boundary conditions are hard to track; encapsulate them once.
- **Decide once.** The caller chooses and calls the function for that choice. A
  callee that receives a mode string and branches on it again is the decision made
  twice; use polymorphism or a lookup only when there are several implementations
  to choose between at run time.
- **Follow the Law of Demeter.** A function knows its direct collaborators only.
  Return the value the caller needs (an id, a total) instead of an object the caller
  must dig through; `create_statement()` returns the statement id, so no caller
  needs to know the statement's internal layout.
- **Separate concurrency.** Threading, multiprocessing and async plumbing live in
  their own module, away from the logic they run.

## 3. Functions

- **Do one thing, and do it well.** "Small" means one responsibility, not a line
  budget. A function that computes a timestamp *and* fetches records is two
  functions; extracting the first makes the second's name true.
- **Names that reveal intent.** `get_successful_payments` must return only successful
  payments; if it returns all of them the name is a bug. Rename or fix.
- **Prefer fewer arguments.** Group values that travel together into one object.
  Never pass a function what it already knows or produces.
- **No flag arguments.** A boolean (or mode string) that selects between two
  behaviours is two functions the caller can choose between directly.
- **No side effects.** Do not mutate inputs; copy before changing a caller's object.
- **Errors are separate logic.** Raise at the point where something is wrong rather
  than returning `None` and forcing a check at every caller:

  ```python
  def application_fee(payment: Payment) -> float:
      if payment.charge is None:
          raise ValueError("Payment has no charge")
      return payment.charge.balance_transaction.fee
  ```

  The return type stays `float`, downstream `Optional` checks disappear, and the
  normal flow reads without interruption. Catch exceptions where you can act on
  them, not around business logic.
- **Layout.** Callers above callees, dependent functions close together, similar
  functions close together, variables declared where they are used.

## 4. Names

- Descriptive and unambiguous; make meaningful distinctions (`source_records` and
  `cleaned_records`, not `data1` and `data2`).
- Pronounceable and searchable: no `rt`, `pv`, `tmp2`. Single letters only for
  loop indices and established mathematical symbols.
- Replace magic numbers with named constants, defined once at module level, in
  `UPPER_CASE`. The same quantity must not appear as a literal in one place and a
  parameter in another.
- No encodings: no type prefixes or suffixes, no Hungarian notation.
- Modules and files are named for what they contain (`stripe_api_helpers`, not
  `processing`), and a name is corrected the moment the thing it names changes.

## 5. Comments

- Explain yourself in code first; a good name removes the need for most comments.
- A comment says **why**: the intent behind a line, a clarification of code that
  cannot be simpler, or a warning of consequences. It does not restate what the code
  does, and it does not repeat a log message or a function name written just below.
- No redundant comments, no obvious noise, no closing-brace comments.
- No commented-out code. Delete it; version control remembers.
- A comment that documents a real trap stays, next to the line it protects.

## 6. Source structure

- Separate concepts vertically with blank lines; keep related code vertically dense.
- Place functions in the downward direction: a function above the functions it calls.
- Keep lines short and use white space to associate related things — the formatter
  does this; do not hand-align columns or fight its output.
- Consistent indentation, one quote style, one import order — all enforced by
  `ruff format` and `ruff check`, so none of it is ever a review topic.

## 7. Data and objects

- Prefer plain data structures (dataclasses, dicts, arrays, tables) to objects that
  are half data and half behaviour. When a class exists, it hides its internal
  structure, does one thing, and has few attributes.
- One representation per thing. A function returns one shape — not "a number, or a
  dict for one special case" — and a parameter has one type. When consumers branch
  on `isinstance`, the producer has left a decision to them.
- A derived value is computed where it is used, not stored beside the values it was
  derived from; two copies of one fact will eventually disagree.
- Base classes know nothing about their derivatives; prefer instance methods to
  static ones; prefer many small functions to one function that takes a code path
  selector.
- Avoid logical dependency: a function must not work correctly only if another was
  called first. Make the dependency an argument.

## 8. Tests

- Readable, fast, independent, repeatable. One behaviour per test; one assertion is
  the ideal, one concept is the rule.
- Tests build their inputs the way production does. A code path that exists only so
  a test fixture can skip a step is a fixture problem, not a feature.
- Every fixed bug gets a test. Run the whole suite, not the file you touched.
- Refactor with a safety net: capture reference outputs before a behaviour-preserving
  change and compare every output after it, listing any intended differences
  explicitly. Refactoring without tests is how a codebase ends up in hell.

## 9. Domain knowledge

Be a domain expert without becoming one. You need enough of the domain to see where
the real boundaries lie — which data belongs on the invoice and which on the
payment, what a statement is for — because without that a responsibility split is
guesswork. At the same time, keep enough distance to bring a fresh technical view:
the domain expert's instructions are the requirements, not the design. Most hard
refactors are solved by this combination, not by more patterns.

## 10. Reading the rules together

Some of the rules above pull against each other. Resolve them like this:

- **"Small functions" and "cohesion".** Small means one responsibility. An entry
  point that reads as one explicit sequence of steps is right at 200 lines; ten
  helpers that hide the sequence are wrong at 20 lines each.
- **"Prefer polymorphism to if/else" and "delete fake abstractions".** Polymorphism
  earns its place when there are several implementations to choose between at run
  time. Two functions and an `if` in the entry point are clearer than a strategy
  class with two subclasses.
- **"Use dependency injection" and "no containers".** Inject by passing arguments.
  A container is justified only when the object graph is too large to build by hand.
- **"Hide internal structure" and "prefer data structures".** Objects with behaviour
  hide their internals; data that is only read and transformed stays a plain
  structure. Do not build hybrids.

## 11. Review checklist

1. Is each piece of logic in the place that changes for the same reason?
2. Is the pipeline explicit in the entry point, with the decisions visible there?
3. Does every abstraction either clarify behaviour or allow an implementation swap?
   If not, is it deleted?
4. Does any argument, setting or stored value restate something already settled?
5. Are errors raised at the source, with no `Optional` return forcing checks downstream?
6. Do names say what the code does, constants exist once, and comments say why?
7. Is there one shape per return value and per parameter?
8. Did the formatter and the full test suite run — and, for a refactor, the
   before/after comparison?

## Sources

- ArjanCodes, *5 Tips for Writing Clean Python Code* —
  <https://www.youtube.com/watch?v=vhdUyGs_f6c>: meaningful names, comments that
  explain why, one responsibility per function and module, error handling as
  separate logic, autoformatting, and being a domain expert without becoming one.
- ArjanCodes, *Why "Clean Code" Often Creates Worse Designs* —
  <https://www.youtube.com/watch?v=U4sPMwAiXco>: cohesion over smallness, deleting
  fake abstractions and containers, a configuration object, an explicit
  load → summarise → export pipeline, behaviour on the data it describes, and
  business rules in one readable place.
- Robert C. Martin, *Clean Code* — the general, design, understandability, naming,
  function, comment, structure, object, test and code-smell rules summarised above.
