// 图谱配色与布局工具：视图组件共用，避免魔法字符串散落
// 色系与 few_shot_cls/lip_fewshot 的 9 个文件夹一一对应（正红/红棕/豆沙/莓果/橘调/裸/奶茶/焦糖/西柚）
export const FAMILY_COLORS = {
  正红色: '#c0392b',
  红棕色: '#8b4513',
  豆沙色: '#c98f96',
  莓果色: '#8e2b5e',
  橘调色: '#e07b39',
  裸色系: '#e3c7ad',
  奶茶色: '#c8a982',
  焦糖色: '#a9682d',
  西柚色: '#ef8a76'
}

export const TYPE_COLORS = {
  口红单品: '#fde2e2',
  品牌: '#dbeafe',
  细分色号: '#e0e7ff',
  大类色系: '#fee2c2',
  质地: '#dcfce7',
  妆效: '#fae8ff',
  肤色: '#fef9c3',
  场景: '#ccfbf1',
  成分: '#e2e8f0'
}

export const TYPE_ORDER = ['口红单品', '品牌', '细分色号', '大类色系', '质地', '妆效', '肤色', '场景', '成分']

export function nodeColor(node) {
  if (node.type === '大类色系' && FAMILY_COLORS[node.id]) return FAMILY_COLORS[node.id]
  return TYPE_COLORS[node.type] || '#e5e7eb'
}

export function typeColor(type) {
  return TYPE_COLORS[type] || '#e5e7eb'
}

/** 从边集合推导 细分色号→大类色系、口红→细分色号 索引 */
export function buildFamilyIndex(edges) {
  const shade2fam = {}
  const lip2shade = {}
  edges.forEach(e => {
    if (e.relation === '归属大类色系') shade2fam[e.source] = e.target
    if (e.relation === '拥有细分类色号') lip2shade[e.source] = e.target
  })
  return { shade2fam, lip2shade }
}

/**
 * 色系分组布局：9 个色系（3 列 × 3 行）各占一块，块内 色系节点 + 细分色号 + 口红；
 * 未归属色系的属性节点（品牌/质地/肤色/场景/成分/妆效）排成底部横带。
 * 色系列表直接取自 FAMILY_COLORS，增删色系不需要改动布局代码。
 */
export function layoutByFamily(allNodes, visible, edges) {
  const { shade2fam, lip2shade } = buildFamilyIndex(edges)
  const fams = Object.keys(FAMILY_COLORS)
  const groupOf = {}

  allNodes.forEach(n => {
    if (n.type === '大类色系') groupOf[n.id] = n.id
    else if (n.type === '细分色号' && shade2fam[n.id]) groupOf[n.id] = shade2fam[n.id]
    else if (n.type === '口红单品' && shade2fam[lip2shade[n.id]]) groupOf[n.id] = shade2fam[lip2shade[n.id]]
  })

  const nodes = []
  const COLS = 3
  const GW = 560
  const GH = 300

  fams.forEach((fam, fi) => {
    const members = allNodes.filter(n => groupOf[n.id] === fam && visible.has(n.id))
    if (!members.length) return
    const lips = members.filter(n => n.type === '口红单品')
    const shades = members.filter(n => n.type === '细分色号')
    const bx = (fi % COLS) * GW
    const by = Math.floor(fi / COLS) * GH

    if (visible.has(fam)) {
      nodes.push({
        id: fam, label: fam, type: '大类色系', x: bx, y: by, size: 34,
        style: { fill: FAMILY_COLORS[fam], stroke: '#7f1d1d', lineWidth: 2 },
        labelCfg: { position: 'bottom', offset: 5, style: { fontSize: 11, fill: '#7f1d1d', fontWeight: 600 } }
      })
    }
    shades.forEach((n, i) => nodes.push({
      id: n.id, label: n.label, type: n.type, x: bx + 100 + i * 92, y: by + 6, size: 20,
      style: { fill: TYPE_COLORS['细分色号'], stroke: '#94a3b8' }
    }))
    lips.forEach((n, i) => nodes.push({
      id: n.id, label: n.label, type: n.type,
      x: bx + 40 + (i % 5) * 96, y: by + 100 + Math.floor(i / 5) * 74, size: 24,
      style: { fill: TYPE_COLORS['口红单品'], stroke: '#94a3b8' }
    }))
  })

  const rest = allNodes.filter(n => !groupOf[n.id] && visible.has(n.id))
  const restTop = Math.ceil(fams.length / COLS) * GH + 30
  TYPE_ORDER.filter(t => rest.some(n => n.type === t)).forEach((t, ti) => {
    rest.filter(n => n.type === t).forEach((n, i) => nodes.push({
      id: n.id, label: n.label, type: n.type,
      x: 50 + i * 112, y: restTop + ti * 86, size: 22,
      style: { fill: TYPE_COLORS[t], stroke: '#94a3b8' }
    }))
  })

  return nodes
}
