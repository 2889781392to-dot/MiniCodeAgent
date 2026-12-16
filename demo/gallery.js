// Only the three embedded projections are selectable. Fragments never become file names.
const template = document.querySelector('main').cloneNode(true);
const headlines = {
  'pig-latin': '两条失败断言，定位一个条件错误',
  'dominoes': '压缩节省了空间，为什么仍会停止？',
  'go-counting': '自测 8 项全绿，独立验收却失败了',
};
const goNotes = {
  80: ['测试失败', '两个单词都在非首位出现 y。模型扫描辅音前缀时越过了它。下方依次是输入、实际结果和期望结果。'],
  84: ['修改条件', '遇到非首位的 y，就停止扫描辅音前缀。保留了单词以 y 开头时的原有行为。'],
  88: ['同命令复验', '编辑后重新执行相同的 Go 测试命令，退出码从 1 变成 0。独立评分另行进行。'],
  98: ['最终结果', '工具批次已用尽，运行时以 limited 停止。已经写入的代码仍可交付，独立验收通过。'],
};

function openCase() {
  const item = payload.cases.find(c => '#' + c.slug === location.hash) || payload.cases[0];
  const main = template.cloneNode(true);
  document.querySelector('main').replaceWith(main);
  document.title = item.title + ' · MiniCodeAgent';
  for (const link of document.querySelectorAll('nav a')) {
    if (link.hash === '#' + item.slug) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  const guide = document.createElement('div');
  guide.className = 'guide';
  main.querySelector('.title').after(guide);
  for (const row of item.rows.filter(r => r.note)) {
    if (item.slug === 'pig-latin') [row.step, row.note] = goNotes[row.seq];
    const step = document.createElement('button');
    step.textContent = '#' + row.seq + '  ' + row.step;
    step.dataset.seq = row.seq;
    step.onclick = () => jump(row.seq);
    guide.append(step);
  }
  const jump = renderTrace(item, row => {
    for (const button of guide.children) {
      button.setAttribute('aria-pressed', String(row?.seq) === button.dataset.seq);
    }
  });
  const byId = id => document.getElementById(id);
  byId('title').textContent = headlines[item.slug];
  byId('source').remove();
  byId('grade').textContent = 'Verifier · ' + item.verifier;
  byId('evidence').textContent = '脱敏回放 · 点击事件查看回执，点击编号追溯调用与审批';
  byId('pending').textContent = item.pending + ' 待处理 · ' + item.unknown + ' 执行状态不确定';
  byId('search').placeholder = '搜索或 #编号';
  byId('search').setAttribute('aria-label', '搜索事件或输入 #编号');
  byId('search').addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      event.target.value = '';
      event.target.dispatchEvent(new Event('input'));
    }
  });
  main.querySelector('footer').textContent =
    '历史执行快照 · 不调用模型，不执行代码。用量来自已记录的回复。工具退出码、运行时终态与独立验收分别记录。';
  main.querySelector('.grid').addEventListener('click', event => {
    if (event.target.closest('.event') && matchMedia('(max-width: 920px)').matches) {
      byId('inspector').scrollIntoView({block: 'nearest'});
    }
  });
}
window.addEventListener('hashchange', openCase);
openCase();
