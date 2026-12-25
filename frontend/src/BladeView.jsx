import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { bladeHalf, tempColor } from './sim.js'

// 3D blade surface (Three.js): airfoil-shaped mesh, vertex colours =
// predicted temperature. Drag to rotate; gentle auto-rotation when idle.
export default function BladeView({ data, inletTemp, field = 'temperature', vmin = 300, vmax, sensors = null, showSensors = false }) {
  const mountRef = useRef(null)
  const stateRef = useRef({})

  useEffect(() => {
    const mount = mountRef.current
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    mount.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100)
    camera.position.set(0, -2.6, 2.2)
    camera.lookAt(0, 0, 0)

    scene.fog = new THREE.Fog(0x080e1b, 6, 12)
    scene.add(new THREE.AmbientLight(0xdfeaff, 0.75))
    const key = new THREE.DirectionalLight(0xffffff, 1.9)
    key.position.set(2.5, -3, 4)
    scene.add(key)
    const rim = new THREE.DirectionalLight(0x22d3ee, 1.5)
    rim.position.set(-4, 2.5, -2)
    scene.add(rim)
    const fill = new THREE.PointLight(0xf59e0b, 6, 9)
    fill.position.set(0, -2.4, 1.6)
    scene.add(fill)
    const grid = new THREE.PolarGridHelper(1.9, 12, 6, 64, 0x1c2947, 0x14203c)
    grid.position.y = -1.05
    grid.material.transparent = true
    grid.material.opacity = 0.5
    scene.add(grid)

    const group = new THREE.Group()
    scene.add(group)
    stateRef.current = { renderer, scene, camera, group, rotX: -0.5, rotY: 0.35, dragging: false }

    const resize = () => {
      const w = mount.clientWidth, h = mount.clientHeight
      renderer.setSize(w, h)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
    }
    resize()
    const ro = new ResizeObserver(resize)
    ro.observe(mount)

    let lastX = 0, lastY = 0
    const el = renderer.domElement
    el.style.cursor = 'grab'
    el.style.touchAction = 'none'
    const down = (e) => { stateRef.current.dragging = true; lastX = e.clientX; lastY = e.clientY }
    const move = (e) => {
      const s = stateRef.current
      if (!s.dragging) return
      s.rotY += (e.clientX - lastX) * 0.01
      s.rotX += (e.clientY - lastY) * 0.01
      s.rotX = Math.max(-1.4, Math.min(0.6, s.rotX))
      lastX = e.clientX; lastY = e.clientY
    }
    const up = () => { stateRef.current.dragging = false }
    el.addEventListener('pointerdown', down)
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)

    let raf
    const tick = () => {
      const s = stateRef.current
      if (!s.dragging) s.rotY += 0.0022
      group.rotation.set(s.rotX, 0, s.rotY)
      renderer.render(scene, camera)
      raf = requestAnimationFrame(tick)
    }
    tick()

    return () => {
      cancelAnimationFrame(raf)
      ro.disconnect()
      el.removeEventListener('pointerdown', down)
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
      renderer.dispose()
      mount.removeChild(el)
    }
  }, [])

  useEffect(() => {
    const s = stateRef.current
    if (!s.group || !data) return
    // clear previous mesh
    while (s.group.children.length) {
      const m = s.group.children.pop()
      m.geometry?.dispose(); m.material?.dispose()
    }
    const { x: xs, y: ys } = data
    const temperature = data[field] || data.temperature
    const ny = ys.length, nx = xs.length
    const positions = [], colors = [], indices = []
    const idx = new Map()
    const T_MIN = vmin
    const T_MAX = vmax ?? inletTemp
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const T = temperature[j][i]
        if (T === null || T === undefined) continue
        const x = xs[i], y = ys[j]
        const { yc, half } = bladeHalf(x)
        const edge = half > 1e-9 ? Math.abs(y - yc) / half : 0
        const z = Math.sqrt(Math.max(0, 1 - edge * edge)) * half * 0.85
        idx.set(j * nx + i, positions.length / 3)
        positions.push((x - 0.5) * 2.4, (y - 0.5) * 1.5, z)
        const [r, g, b] = tempColor((T - T_MIN) / Math.max(T_MAX - T_MIN, 1))
        colors.push(r / 255, g / 255, b / 255)
      }
    }
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const a = idx.get(j * nx + i), b = idx.get(j * nx + i + 1)
        const c = idx.get((j + 1) * nx + i), d = idx.get((j + 1) * nx + i + 1)
        if ([a, b, c, d].some((v) => v === undefined)) continue
        indices.push(a, b, c, b, d, c)
      }
    }
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
    geo.setIndex(indices)
    geo.computeVertexNormals()
    const mesh = new THREE.Mesh(
      geo,
      new THREE.MeshStandardMaterial({
        vertexColors: true, side: THREE.DoubleSide,
        roughness: 0.34, metalness: 0.32, flatShading: false,
      })
    )
    s.group.add(mesh)
    // Extruded solid: mirrored back surface (pressure side) so the blade
    // reads as a true 3D body with thickness, not a single sheet.
    const backPos = []
    for (let i = 0; i < positions.length; i += 3)
      backPos.push(positions[i], positions[i + 1], -positions[i + 2] - 0.03)
    const backGeo = new THREE.BufferGeometry()
    backGeo.setAttribute('position', new THREE.Float32BufferAttribute(backPos, 3))
    backGeo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
    backGeo.setIndex(indices)
    backGeo.computeVertexNormals()
    const backMesh = new THREE.Mesh(backGeo, new THREE.MeshStandardMaterial({
      vertexColors: true, side: THREE.DoubleSide,
      roughness: 0.42, metalness: 0.28,
    }))
    s.group.add(backMesh)
    // wireframe overlay for the "mesh / digital twin" look
    const wire = new THREE.Mesh(
      geo,
      new THREE.MeshBasicMaterial({ wireframe: true, color: 0x070b14, transparent: true, opacity: 0.08 })
    )
    s.group.add(wire)
    // virtual sensor markers
    if (showSensors && sensors?.length) {
      const dotGeo = new THREE.SphereGeometry(0.022, 12, 12)
      const dotMat = new THREE.MeshBasicMaterial({ color: 0xffffff })
      const ringMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee })
      for (const sen of sensors) {
        const { yc, half } = bladeHalf(sen.x)
        const edge = half > 1e-9 ? Math.abs(sen.y - yc) / half : 0
        const z = Math.sqrt(Math.max(0, 1 - edge * edge)) * half * 0.85 + 0.02
        const dot = new THREE.Mesh(dotGeo, dotMat)
        dot.position.set((sen.x - 0.5) * 2.4, (sen.y - 0.5) * 1.5, z)
        s.group.add(dot)
        const ring = new THREE.Mesh(new THREE.SphereGeometry(0.034, 12, 12),
          new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true, transparent: true, opacity: 0.7 }))
        ring.position.copy(dot.position)
        s.group.add(ring)
      }
    }
  }, [data, inletTemp, field, vmin, vmax, sensors, showSensors])

  return <div ref={mountRef} className="blade-view" aria-label="3D turbine blade temperature visualisation" />
}
