// Two-state model in ps. The stationary transport and the injection experiment
// share rates but use different initial and stopping conditions.
(() => {
  function setup() {
    const root = document.getElementById('capture-demo');
    if (!root) return;
    const field = (name) => root.querySelector('#capture-' + name);
    const c = 0.0588729252573, r = 0.00851045117597;
    const x = t => 56 + 4.44 * t;
    const y = p => 194 - 176 * p;
    const entry = t => -Math.expm1(-c * t);
    const current = t => -Math.expm1(-(c + r) * t) * c / (c + r);
    for (const [name, probability] of [['entry', entry], ['current', current]]) {
      const path = Array.from({ length: 201 }, (_, i) =>
        (i ? 'L' : 'M') + x(i / 2) + ' ' + y(probability(i / 2)));
      field(name).setAttribute('d', path.join(' '));
    }
    function update() {
      const t = Number(field('time').value);
      field('selected').value = t + ' ps';
      field('cursor').setAttribute('d', 'M' + x(t) + ' 18V194');
      for (const [dot, label, value] of [['entry-dot', 'p', entry(t)], ['current-dot', 'q', current(t)]]) {
        field(dot).setAttribute('cx', x(t));
        field(dot).setAttribute('cy', y(value));
        field(label).textContent = (100 * value).toFixed(2) + '%';
      }
    }
    field('time').addEventListener('input', update);
    field('reset').addEventListener('click', () => {
      field('time').value = '20';
      update();
    });
    update();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', setup);
  else setup();
})();
